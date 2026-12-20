"""
RiceGuard AI - Rice Leaf Disease Detection (Flask backend)
==========================================================

Serves a single-page web app and a JSON prediction API backed by the
pre-trained MobileNetV2 model supplied by the project owner
(``model/rice_leaf_model.keras``).

The inference pipeline is a faithful copy of the notebook's prediction cells:

    img       = image.load_img(path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = mobilenet_v2.preprocess_input(img_array)   # [0, 255] -> [-1, 1]
    probs     = model.predict(img_array)                   # softmax over 3 classes

Class index mapping (do not reorder)
------------------------------------
The notebook built its labels with::

    diseases = ["Leaf smut", "brown spot", "Bacterial leaf blight"]
    for label, disease in enumerate(diseases):
        ...  y.append(label)

so the model's output neuron order is:

    0 -> Leaf Smut
    1 -> Brown Spot
    2 -> Bacterial Leaf Blight

This was verified against the saved ``.keras`` archive and empirically against
all 119 images of the original dataset (79.83% top-1 accuracy with this order,
diagonal-dominant confusion matrix).  Internal indices and dataset folder names
are never sent to the browser - only the human-readable display names below.
"""

from __future__ import annotations

import logging
import os
import tempfile
import threading
import warnings
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Environment tweaks must happen before TensorFlow is imported.
# ---------------------------------------------------------------------------
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")  # CPU inference is plenty here
# oneDNN's CPU kernels can show multi-second thread-synchronisation latency for
# single-image batches on some CPUs (measured ~10 s vs ~0.2 s per leaf here, with
# identical outputs).  The standard kernels are used by default; set
# TF_ENABLE_ONEDNN_OPTS=1 in the environment to opt back in.
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

from flask import Flask, Response, jsonify, render_template, request
from flask.typing import ResponseReturnValue
from PIL import Image, UnidentifiedImageError
from werkzeug.datastructures import FileStorage
from werkzeug.exceptions import HTTPException

import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing import image as keras_image

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "model" / "rice_leaf_model.keras"
MODEL_PATH = Path(os.environ.get("MODEL_PATH", str(DEFAULT_MODEL_PATH)))

# Notebook constants
IMG_SIZE: tuple[int, int] = (224, 224)  # notebook: IMG_SIZE = 224, target_size=(224, 224)

# Upload rules
MAX_UPLOAD_BYTES = 8 * 1024 * 1024  # 8 MB per request
MAX_IMAGE_PIXELS = 40_000_000  # reject decompression bombs / absurd dimensions
MIN_IMAGE_SIDE = 32  # px
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}

# ---------------------------------------------------------------------------
# Human-readable class catalogue
# ---------------------------------------------------------------------------
# IMPORTANT: the tuple order is the model's output order (see module docstring).
CLASS_NAMES: tuple[str, ...] = (
    "Leaf Smut",  # index 0
    "Brown Spot",  # index 1
    "Bacterial Leaf Blight",  # index 2
)

DISEASE_CATALOG: dict[str, dict[str, Any]] = {
    "Leaf Smut": {
        "category": "Fungal disease",
        "pathogen": "Entyloma oryzae",
        "summary": (
            "A fungal infection that typically appears late in the season as small, "
            "raised, dark spots on rice leaves. It usually reduces vigour rather than "
            "destroying the whole crop."
        ),
        "symptoms": [
            "Small, raised black or dark-brown pustules scattered over the leaf blade",
            "Spots that may merge into irregular dark patches as the disease advances",
            "Most noticeable on older leaves and towards the end of the season",
        ],
        "advisory": [
            "Keep nitrogen balanced and avoid excess late-season top-dressing",
            "Clear or incorporate infected stubble after harvest",
            "Choose certified, healthy seed and locally recommended tolerant varieties",
            "Ask an agronomist before applying a fungicide - it is often not economic",
        ],
    },
    "Brown Spot": {
        "category": "Fungal disease",
        "pathogen": "Bipolaris oryzae",
        "summary": (
            "A common fungal disease that produces oval brown lesions on leaves and "
            "grains. It is often a sign of stressed plants growing in nutrient-poor "
            "soils and can weaken seedlings."
        ),
        "symptoms": [
            "Small, circular to oval brown lesions, often with a grey centre and yellow halo",
            "Spots on seedlings and older leaves; severely affected leaves may dry up",
            "Dark discoloration of grains and poor grain filling in heavy infections",
        ],
        "advisory": [
            "Correct soil fertility - adequate potassium, silicon and organic matter help",
            "Use treated, certified seed and grow resistant or tolerant varieties",
            "Avoid water stress and keep fields well managed",
            "Seek local guidance on fungicide seed treatment or sprays for severe cases",
        ],
    },
    "Bacterial Leaf Blight": {
        "category": "Bacterial disease",
        "pathogen": "Xanthomonas oryzae pv. oryzae",
        "summary": (
            "One of the most destructive bacterial diseases of rice. It causes pale, "
            "water-soaked stripes along leaf edges that can turn yellow-white and "
            "wilt the leaf. Warm, humid and flooded conditions favour it."
        ),
        "symptoms": [
            "Water-soaked, yellowish stripes starting at the leaf tip or margins",
            "Leaves that turn pale yellow-white, curl and dry as the infection spreads",
            "Milky or cloudy bacterial ooze on cut leaves early in the morning",
        ],
        "advisory": [
            "Avoid excessive nitrogen fertiliser and deep, continuous flooding",
            "Do not clip seedling tips during transplanting - it spreads the bacteria",
            "Remove infected stubble and avoid moving equipment between wet fields",
            "Grow resistant varieties; use copper-based products only as locally advised",
        ],
    },
}

DISCLAIMER = (
    "RiceGuard AI is a screening aid, not a laboratory diagnosis. "
    "Always confirm findings with a qualified agronomist before treating a crop."
)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
class UploadError(Exception):
    """A user-fixable problem with the uploaded file (maps to a 4xx response)."""

    def __init__(self, code: str, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status


# ---------------------------------------------------------------------------
# Model service - loaded once per process, reused for every request
# ---------------------------------------------------------------------------
class ModelService:
    """Wraps the Keras model and the notebook's exact preprocessing pipeline."""

    def __init__(self, model_path: Path) -> None:
        self._model_path = Path(model_path)
        self._model: tf.keras.Model | None = None
        self._lock = threading.Lock()  # Keras predict is serialised across threads

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def model_path(self) -> Path:
        return self._model_path

    def load(self) -> None:
        """Load the .keras model once and validate its input/output shapes."""
        if self._model is not None:
            return
        if not self._model_path.is_file():
            raise FileNotFoundError(
                f"Model file not found at '{self._model_path}'. "
                "Place rice_leaf_model.keras inside the model/ folder."
            )

        logger.info("Loading model from %s", self._model_path)
        # compile=False: we only run inference, so the training optimizer is not needed.
        model = tf.keras.models.load_model(self._model_path, compile=False)

        input_shape = tuple(model.input_shape)
        output_shape = tuple(model.output_shape)
        if input_shape[1:] != (IMG_SIZE[0], IMG_SIZE[1], 3):
            raise RuntimeError(
                f"Unexpected model input shape {input_shape}; expected (None, 224, 224, 3)."
            )
        if len(output_shape) != 2 or output_shape[-1] != len(CLASS_NAMES):
            raise RuntimeError(
                f"Unexpected model output shape {output_shape}; "
                f"expected (None, {len(CLASS_NAMES)})."
            )

        # Warm-up call: traces the inference graph once at startup so the very
        # first user request is fast, and surfaces any runtime problem early.
        warmup = np.zeros((1, IMG_SIZE[0], IMG_SIZE[1], 3), dtype=np.float32)

        
        warmup_out = model.predict(warmup, verbose=0)
        if tuple(warmup_out.shape) != (1, len(CLASS_NAMES)):
            raise RuntimeError(
                f"Unexpected warm-up output shape {tuple(warmup_out.shape)}; "
                f"expected (1, {len(CLASS_NAMES)})."
            )

        self._model = model
        logger.info(
            "Model ready: input %s, output %s, %.2fM parameters",
            input_shape,
            output_shape,
            model.count_params() / 1_000_000,
        )

    # -- public API ---------------------------------------------------------
    def predict_upload(self, file: FileStorage | None) -> dict[str, Any]:
        """Validate an uploaded file, preprocess it and return display-ready results."""
        self._ensure_loaded()
        tmp_path: Path | None = None
        try:
            tmp_path, _ = self._persist_upload(file)
            self._validate_image(tmp_path)
            batch = self._preprocess(tmp_path)
            return self._infer(batch)
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    # -- internals ----------------------------------------------------------
    def _ensure_loaded(self) -> None:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    self.load()

    @staticmethod
    def _persist_upload(file: FileStorage | None) -> tuple[Path, int]:
        """Check the filename/extension, then stream the upload to a temp file."""
        if file is None or not (file.filename or "").strip():
            raise UploadError("missing_file", "Please choose a rice leaf photo to analyze.")

        original_name = file.filename.strip()
        extension = Path(original_name).suffix.lower().lstrip(".")
        if extension not in ALLOWED_EXTENSIONS:
            raise UploadError(
                "unsupported_type",
                "Unsupported file type. Please upload a JPG, PNG or WEBP image.",
            )

        # The client-supplied name is never used for the path - only the allow-listed suffix.
        suffix = ".jpg" if extension == "jpeg" else f".{extension}"
        fd, tmp_name = tempfile.mkstemp(prefix="riceguard_", suffix=suffix)
        os.close(fd)
        tmp_path = Path(tmp_name)

        size = 0
        try:
            with tmp_path.open("wb") as destination:
                while True:
                    chunk = file.stream.read(256 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > MAX_UPLOAD_BYTES:
                        raise UploadError(
                            "file_too_large",
                            "That image is larger than 8 MB. Please choose a smaller photo and try again.",
                            status=413,
                        )
                    destination.write(chunk)
            if size == 0:
                raise UploadError(
                    "invalid_image",
                    "That file is empty. Please choose a different photo.",
                )
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        return tmp_path, size

    @staticmethod
    def _validate_image(tmp_path: Path) -> None:
        """Confirm the temp file is a real, decodable, reasonably sized image."""
        too_many_pixels = UploadError(
            "invalid_image",
            "That image's dimensions are too large to analyze. Please resize it and try again.",
        )
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(tmp_path) as probe:
                    image_format = (probe.format or "").upper()
                    if image_format not in ALLOWED_IMAGE_FORMATS:
                        raise UploadError(
                            "invalid_image",
                            "That file isn't a supported image. Please upload a JPG, PNG or WEBP photo.",
                        )
                    width, height = probe.size
                    if width < MIN_IMAGE_SIDE or height < MIN_IMAGE_SIDE:
                        raise UploadError(
                            "invalid_image",
                            f"That image is too small to analyze. Please use a photo at least "
                            f"{MIN_IMAGE_SIDE} x {MIN_IMAGE_SIDE} pixels.",
                        )
                    if width * height > MAX_IMAGE_PIXELS:
                        raise too_many_pixels
                    probe.verify()  # structural check (checksums, headers, ...)

            # verify() leaves the file unusable, so reopen and fully decode it.
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(tmp_path) as decoded:
                    if decoded.width * decoded.height > MAX_IMAGE_PIXELS:
                        raise too_many_pixels
                    decoded.load()
        except UploadError:
            raise
        except (
            UnidentifiedImageError,
            Image.DecompressionBombError,
            Image.DecompressionBombWarning,
            OSError,
            SyntaxError,
            ValueError,
            EOFError,
        ) as exc:
            raise UploadError(
                "invalid_image",
                "We couldn't read that image. It may be damaged or not a real image file. "
                "Please try another JPG, PNG or WEBP photo.",
            ) from exc

    @staticmethod
    def _preprocess(tmp_path: Path) -> np.ndarray:
        """Exact preprocessing from the notebook's prediction cells."""
        try:
            img = keras_image.load_img(str(tmp_path), target_size=IMG_SIZE)
            img_array = keras_image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0)
            img_array = preprocess_input(img_array)  # MobileNetV2: [0, 255] -> [-1, 1]
        except Exception as exc:  # pragma: no cover - validation should catch bad files
            raise UploadError(
                "invalid_image",
                "We couldn't prepare that image for analysis. Please try a different photo.",
            ) from exc
        return img_array

    def _infer(self, batch: np.ndarray) -> dict[str, Any]:
        """Run the softmax model and convert probabilities to display-ready data."""
        model = self._model
        if model is None:  # pragma: no cover - guarded by _ensure_loaded
            raise RuntimeError("Model is not loaded.")

        with self._lock:
            raw = model(batch, training=False).numpy()

        probabilities = np.asarray(raw, dtype=np.float64).reshape(-1)
        if probabilities.size != len(CLASS_NAMES) or not np.all(np.isfinite(probabilities)):
            raise RuntimeError(f"Unexpected model output: {raw!r}")
        if probabilities.min() < -1e-9 or probabilities.max() > 1.0 + 1e-9:
            raise RuntimeError("Model output is not a probability distribution.")
        if probabilities.sum() <= 0:
            raise RuntimeError("Model output sums to zero.")

        # Rank classes by probability; ties keep the model's natural order.
        ranked = sorted(range(len(CLASS_NAMES)), key=lambda i: float(probabilities[i]), reverse=True)
        top_index = ranked[0]
        top_name = CLASS_NAMES[top_index]
        info = DISEASE_CATALOG[top_name]

        prediction = {
            "disease": top_name,
            "confidence": round(float(probabilities[top_index]) * 100.0, 2),
            "category": info["category"],
            "pathogen": info["pathogen"],
            "summary": info["summary"],
            "symptoms": list(info["symptoms"]),
            "advisory": list(info["advisory"]),
        }
        alternatives = [
            {
                "disease": CLASS_NAMES[index],
                "confidence": round(float(probabilities[index]) * 100.0, 2),
            }
            for index in ranked[1:]
        ]
        return {"prediction": prediction, "alternatives": alternatives}


# ---------------------------------------------------------------------------
# Flask application
# ---------------------------------------------------------------------------
logger = logging.getLogger("riceguard")

CONTENT_SECURITY_POLICY = (
    "default-src 'self'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'; "
    "img-src 'self' data: blob:; style-src 'self' https://fonts.googleapis.com; "
    "font-src 'self' https://fonts.gstatic.com; script-src 'self'; connect-src 'self'; "
    "object-src 'none'"
)


def _error_response(code: str, message: str, status: int) -> Response:
    response = jsonify({"success": False, "error": {"code": code, "message": message}})
    response.status_code = status
    return response


def create_app(model_path: Path | str | None = None) -> Flask:
    """Application factory. Loads the model once and registers all routes."""
    app = Flask(__name__)
    app.config.update(MAX_CONTENT_LENGTH=MAX_UPLOAD_BYTES)
    app.json.sort_keys = False  # keep a readable, stable key order in API responses

    # Load the model exactly once, when the application starts.
    service = ModelService(Path(model_path) if model_path is not None else MODEL_PATH)
    service.load()
    app.extensions["model_service"] = service

    # -- pages --------------------------------------------------------------
    @app.get("/")
    def index() -> str:
        return render_template("index.html")

    # -- API ----------------------------------------------------------------
    @app.get("/api/health")
    def health() -> ResponseReturnValue:
        loaded = service.is_loaded
        return (
            jsonify({"status": "ok" if loaded else "unavailable", "model_loaded": loaded}),
            200 if loaded else 503,
        )

    @app.post("/api/predict")
    def predict() -> ResponseReturnValue:
        try:
            result = service.predict_upload(request.files.get("image"))
        except UploadError as exc:
            logger.info("Rejected upload (%s): %s", exc.code, exc.message)
            return _error_response(exc.code, exc.message, exc.status)
        except HTTPException:
            # e.g. 413 from MAX_CONTENT_LENGTH while parsing the multipart body;
            # let Flask's HTTP error handler turn it into a JSON error response.
            raise
        except Exception:
            logger.exception("Prediction failed unexpectedly")
            return _error_response(
                "prediction_failed",
                "We couldn't analyze that image right now. Please try again in a moment.",
                500,
            )

        top = result["prediction"]
        logger.info("Prediction: %s (%.2f%%)", top["disease"], top["confidence"])
        return jsonify({"success": True, **result, "disclaimer": DISCLAIMER})

    # -- error handlers -----------------------------------------------------
    @app.errorhandler(HTTPException)
    def handle_http_exception(error: HTTPException) -> ResponseReturnValue:
        if not request.path.startswith("/api/"):
            return error.get_response()
        code = error.code or 500
        if code == 404:
            return _error_response("not_found", "The requested endpoint does not exist.", 404)
        if code == 405:
            return _error_response(
                "method_not_allowed", "That method is not allowed for this endpoint.", 405
            )
        if code == 413:
            return _error_response(
                "file_too_large",
                "That image is larger than 8 MB. Please choose a smaller photo and try again.",
                413,
            )
        return _error_response("http_error", error.description or "Request failed.", code)

    @app.errorhandler(Exception)
    def handle_unexpected_error(error: Exception) -> ResponseReturnValue:
        if isinstance(error, HTTPException):
            return handle_http_exception(error)
        logger.exception("Unhandled error on %s", request.path)
        if request.path.startswith("/api/"):
            return _error_response(
                "internal_error",
                "Something went wrong on our side. Please try again in a moment.",
                500,
            )
        return ("Something went wrong on our side. Please try again in a moment.", 500)

    # -- response headers ---------------------------------------------------
    @app.after_request
    def add_security_headers(response: Response) -> Response:
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault(
            "Permissions-Policy", "camera=(), microphone=(), geolocation=()"
        )
        response.headers.setdefault("Content-Security-Policy", CONTENT_SECURITY_POLICY)
        return response

    return app


def _configure_logging() -> None:
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=os.environ.get("LOG_LEVEL", "INFO").upper(),
            format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )


_configure_logging()

# WSGI entry point: `gunicorn app:app` / `flask --app app run` / `python app.py`.
# Importing this module loads the model once per worker process.
app = create_app()


if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    logger.info("Starting RiceGuard AI on http://%s:%s/", host, port)
    # use_reloader=False keeps the model loaded exactly once (no duplicate process).
    app.run(host=host, port=port, debug=debug, threaded=True, use_reloader=False)
