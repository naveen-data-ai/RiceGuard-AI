"""Automated tests for the RiceGuard AI Flask app.

Run from the project root (the project's virtualenv or Anaconda Python):

    python -m unittest discover -s tests -v

The tests exercise the real Keras model through Flask's test client, using
three real rice-leaf photos in ``tests/fixtures/`` (one per class).
"""

from __future__ import annotations

import io
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

# Keep TensorFlow quiet before it is imported by app.py.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402

import app as app_module  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"
DISPLAY_NAMES = {"Leaf Smut", "Brown Spot", "Bacterial Leaf Blight"}
# Exact spellings used by the original dataset folders — must never reach the browser.
# (The natural phrase "brown spots" may appear in prose, so the lowercase form is
# only checked in API responses, where disease names are always title-cased.)
DATASET_FOLDER_LABELS = ("Leaf smut", "Brown spot", "Bacterial leaf blight")
EXPECTED_PREDICTION_KEYS = {
    "disease",
    "confidence",
    "category",
    "pathogen",
    "summary",
    "symptoms",
    "advisory",
}


def load_fixture(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


class RiceGuardApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = app_module.app
        cls.app.config.update(TESTING=True)
        cls.client = cls.app.test_client()
        cls.service = cls.app.extensions["model_service"]

    # -- helpers ------------------------------------------------------------
    def post_image(self, filename, data, content_type="image/jpeg"):
        return self.client.post(
            "/api/predict",
            data={"image": (io.BytesIO(data), filename, content_type)},
            content_type="multipart/form-data",
        )

    def predict_bytes(self, filename, data, content_type="image/jpeg"):
        response = self.post_image(filename, data, content_type)
        self.assertEqual(
            response.status_code, 200, msg=response.get_data(as_text=True)[:400]
        )
        self.assertEqual(response.mimetype, "application/json")
        payload = response.get_json()
        self.assertIs(payload["success"], True)
        return payload, response

    def predict_fixture(self, fixture_name, upload_name=None):
        return self.predict_bytes(upload_name or fixture_name, load_fixture(fixture_name))

    def assert_error(self, response, status, code):
        self.assertEqual(response.status_code, status)
        self.assertEqual(response.mimetype, "application/json")
        payload = response.get_json()
        self.assertIs(payload["success"], False)
        self.assertEqual(payload["error"]["code"], code)
        self.assertTrue(payload["error"]["message"])
        self.assertEqual(set(payload), {"success", "error"})
        return payload

    # -- page & static assets ----------------------------------------------
    def test_index_page_renders(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.mimetype, "text/html")
        html = response.get_data(as_text=True)
        for needle in (
            "RiceGuard AI",
            "Leaf health scanner",
            "id=\"dropzone\"",
            "id=\"fileInput\"",
            "id=\"resultPanel\"",
            "/static/css/style.css",
            "/static/js/script.js",
            "/static/images/rice-field-hero.jpg",
        ):
            self.assertIn(needle, html)

    def test_index_has_no_internal_labels_or_inline_code(self):
        html = self.client.get("/").get_data(as_text=True)
        for label in DATASET_FOLDER_LABELS:
            self.assertNotIn(label, html, msg=f"Internal label leaked into page: {label!r}")
        # CSP-safe markup: no inline style attributes, every <script> has a src.
        self.assertNotIn(" style=", html)
        for tag in re.findall(r"<script\b[^>]*>", html):
            self.assertIn("src=", tag)
        self.assertNotIn("<style", html)

    def test_static_assets_are_served(self):
        for path in (
            "/static/css/style.css",
            "/static/js/script.js",
            "/static/images/rice-field-hero.jpg",
            "/static/images/rice-ears.jpg",
            "/static/images/favicon.svg",
        ):
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 200)
                self.assertGreater(len(response.get_data()), 100)
                response.close()

    def test_security_headers(self):
        response = self.client.get("/")
        self.assertEqual(response.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(response.headers.get("X-Frame-Options"), "DENY")
        self.assertEqual(
            response.headers.get("Referrer-Policy"), "strict-origin-when-cross-origin"
        )
        csp = response.headers.get("Content-Security-Policy", "")
        self.assertIn("default-src 'self'", csp)
        self.assertIn("frame-ancestors 'none'", csp)
        self.assertIn("script-src 'self'", csp)
        self.assertNotIn("unsafe-inline", csp)

    # -- health & model lifecycle ------------------------------------------
    def test_health(self):
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), {"status": "ok", "model_loaded": True})

    def test_model_is_loaded_once_and_reused(self):
        self.assertTrue(self.service.is_loaded)
        model_before = self.service._model
        self.service.load()  # calling load again must be a no-op
        self.assertIs(self.service._model, model_before)

    def test_missing_model_file_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                app_module.create_app(model_path=Path(tmp) / "does_not_exist.keras")

    # -- real predictions ---------------------------------------------------
    def test_predict_leaf_smut(self):
        payload, _ = self.predict_fixture("leaf_smut.jpg")
        prediction = payload["prediction"]
        self.assertEqual(prediction["disease"], "Leaf Smut")
        self.assertGreater(prediction["confidence"], 85.0)
        self.assertLessEqual(prediction["confidence"], 100.0)
        self.assertEqual(prediction["category"], "Fungal disease")
        self.assertIn("Entyloma oryzae", prediction["pathogen"])
        self.assertTrue(prediction["summary"])
        self.assertGreaterEqual(len(prediction["symptoms"]), 2)
        self.assertGreaterEqual(len(prediction["advisory"]), 2)

    def test_predict_brown_spot(self):
        payload, _ = self.predict_fixture("brown_spot.jpg")
        prediction = payload["prediction"]
        self.assertEqual(prediction["disease"], "Brown Spot")
        self.assertGreater(prediction["confidence"], 85.0)
        self.assertEqual(prediction["category"], "Fungal disease")
        self.assertIn("Bipolaris oryzae", prediction["pathogen"])

    def test_predict_bacterial_leaf_blight(self):
        payload, _ = self.predict_fixture("bacterial_leaf_blight.jpg")
        prediction = payload["prediction"]
        self.assertEqual(prediction["disease"], "Bacterial Leaf Blight")
        self.assertGreater(prediction["confidence"], 85.0)
        self.assertEqual(prediction["category"], "Bacterial disease")
        self.assertIn("Xanthomonas oryzae", prediction["pathogen"])

    def test_response_shape_and_probability_sanity(self):
        for fixture in ("leaf_smut.jpg", "brown_spot.jpg", "bacterial_leaf_blight.jpg"):
            with self.subTest(fixture=fixture):
                payload, _ = self.predict_fixture(fixture)
                self.assertEqual(
                    set(payload), {"success", "prediction", "alternatives", "disclaimer"}
                )
                prediction = payload["prediction"]
                self.assertEqual(set(prediction), EXPECTED_PREDICTION_KEYS)
                self.assertIn(prediction["disease"], DISPLAY_NAMES)
                self.assertIsInstance(prediction["confidence"], (int, float))
                self.assertIn("screening aid", payload["disclaimer"])

                alternatives = payload["alternatives"]
                self.assertEqual(len(alternatives), 2)
                alt_names = []
                for alt in alternatives:
                    self.assertEqual(set(alt), {"disease", "confidence"})
                    self.assertIn(alt["disease"], DISPLAY_NAMES)
                    self.assertGreaterEqual(alt["confidence"], 0.0)
                    alt_names.append(alt["disease"])
                # Runner-ups are distinct from the top prediction and from each other.
                self.assertEqual(len(set(alt_names)), 2)
                self.assertNotIn(prediction["disease"], alt_names)
                self.assertEqual(set(alt_names) | {prediction["disease"]}, DISPLAY_NAMES)

                total = prediction["confidence"] + sum(a["confidence"] for a in alternatives)
                self.assertAlmostEqual(total, 100.0, delta=0.1)
                # Alternatives are ordered from most to least likely.
                self.assertGreaterEqual(alternatives[0]["confidence"], alternatives[1]["confidence"])
                self.assertGreaterEqual(prediction["confidence"], alternatives[0]["confidence"])

    def test_response_never_exposes_internal_labels_or_indices(self):
        raw_bodies = []
        for fixture in ("leaf_smut.jpg", "brown_spot.jpg", "bacterial_leaf_blight.jpg"):
            _, response = self.predict_fixture(fixture)
            raw_bodies.append(response.get_data(as_text=True))

        combined = "\n".join(raw_bodies)
        for label in DATASET_FOLDER_LABELS + ("brown spot",):
            self.assertNotIn(label, combined, msg=f"Internal label leaked: {label!r}")

        for body in raw_bodies:
            payload = json.loads(body)
            self.assertNotIn("class", payload)
            self.assertNotIn("indices", payload)
            self.assertNotIn("probabilities", payload)
            self.assertNotIn("class_index", payload["prediction"])
            for value in payload["prediction"].values():
                self.assertNotIsInstance(value, int)  # no raw integer indices anywhere

    # -- image format handling ---------------------------------------------
    def test_rgba_png_upload(self):
        with Image.open(FIXTURES / "brown_spot.jpg") as source:
            buffer = io.BytesIO()
            source.convert("RGBA").save(buffer, format="PNG")
        payload, _ = self.predict_bytes("leaf rgba.png", buffer.getvalue(), "image/png")
        self.assertEqual(payload["prediction"]["disease"], "Brown Spot")
        self.assertGreater(payload["prediction"]["confidence"], 80.0)

    def test_grayscale_jpeg_upload(self):
        with Image.open(FIXTURES / "leaf_smut.jpg") as source:
            buffer = io.BytesIO()
            source.convert("L").save(buffer, format="JPEG", quality=92)
        payload, _ = self.predict_bytes("leaf-gray.jpeg", buffer.getvalue(), "image/jpeg")
        self.assertEqual(payload["prediction"]["disease"], "Leaf Smut")
        self.assertGreater(payload["prediction"]["confidence"], 75.0)

    def test_webp_upload(self):
        with Image.open(FIXTURES / "bacterial_leaf_blight.jpg") as source:
            buffer = io.BytesIO()
            source.save(buffer, format="WEBP", quality=92)
        payload, _ = self.predict_bytes("leaf.webp", buffer.getvalue(), "image/webp")
        self.assertEqual(payload["prediction"]["disease"], "Bacterial Leaf Blight")
        self.assertGreater(payload["prediction"]["confidence"], 80.0)

    def test_uppercase_extension_is_accepted(self):
        payload, _ = self.predict_bytes("LEAF.JPG", load_fixture("brown_spot.jpg"))
        self.assertEqual(payload["prediction"]["disease"], "Brown Spot")

    # -- invalid uploads ----------------------------------------------------
    def test_missing_file(self):
        response = self.client.post("/api/predict", data={}, content_type="multipart/form-data")
        self.assert_error(response, 400, "missing_file")

    def test_wrong_form_field_name(self):
        response = self.client.post(
            "/api/predict",
            data={"photo": (io.BytesIO(load_fixture("brown_spot.jpg")), "leaf.jpg", "image/jpeg")},
            content_type="multipart/form-data",
        )
        self.assert_error(response, 400, "missing_file")

    def test_empty_filename(self):
        response = self.client.post(
            "/api/predict",
            data={"image": (io.BytesIO(b"abc"), "", "application/octet-stream")},
            content_type="multipart/form-data",
        )
        self.assert_error(response, 400, "missing_file")

    def test_unsupported_extension(self):
        for filename in ("notes.txt", "animation.gif", "document.pdf", "no_extension"):
            with self.subTest(filename=filename):
                response = self.post_image(filename, b"hello world")
                self.assert_error(response, 400, "unsupported_type")

    def test_corrupt_image_with_jpg_extension(self):
        response = self.post_image("broken.jpg", b"this is definitely not a jpeg file")
        payload = self.assert_error(response, 400, "invalid_image")
        self.assertIn("couldn't read", payload["error"]["message"])

    def test_empty_file(self):
        response = self.post_image("empty.png", b"", "image/png")
        payload = self.assert_error(response, 400, "invalid_image")
        self.assertIn("empty", payload["error"]["message"].lower())

    def test_gif_disguised_as_png(self):
        with Image.open(FIXTURES / "brown_spot.jpg") as source:
            buffer = io.BytesIO()
            source.convert("P").save(buffer, format="GIF")
        response = self.post_image("fake.png", buffer.getvalue(), "image/png")
        self.assert_error(response, 400, "invalid_image")

    def test_truncated_jpeg(self):
        truncated = load_fixture("bacterial_leaf_blight.jpg")[:2048]
        response = self.post_image("truncated.jpg", truncated)
        self.assert_error(response, 400, "invalid_image")

    def test_image_too_small(self):
        buffer = io.BytesIO()
        Image.new("RGB", (16, 16), (40, 120, 60)).save(buffer, format="PNG")
        response = self.post_image("tiny.png", buffer.getvalue(), "image/png")
        payload = self.assert_error(response, 400, "invalid_image")
        self.assertIn("too small", payload["error"]["message"].lower())

    def test_oversized_upload(self):
        oversized = b"\xff" * (8 * 1024 * 1024 + 64)
        response = self.post_image("huge.jpg", oversized)
        self.assert_error(response, 413, "file_too_large")

    def test_prediction_still_works_after_errors(self):
        self.post_image("broken.jpg", b"junk")
        payload, _ = self.predict_fixture("brown_spot.jpg")
        self.assertEqual(payload["prediction"]["disease"], "Brown Spot")

    # -- API error handling -------------------------------------------------
    def test_unknown_api_route_returns_json_404(self):
        response = self.client.get("/api/does-not-exist")
        self.assert_error(response, 404, "not_found")

    def test_wrong_method_returns_json_405(self):
        response = self.client.get("/api/predict")
        self.assert_error(response, 405, "method_not_allowed")

    # -- privacy: temporary uploads are removed ----------------------------
    def test_temporary_upload_is_deleted_after_prediction(self):
        temp_dir = Path(tempfile.gettempdir())
        before = {p.name for p in temp_dir.glob("riceguard_*")}
        self.predict_fixture("leaf_smut.jpg")
        self.post_image("broken.jpg", b"junk")
        after = {p.name for p in temp_dir.glob("riceguard_*")}
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main(verbosity=2)
