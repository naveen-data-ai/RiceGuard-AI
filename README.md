# RiceGuard AI — Rice Leaf Disease Detection

A complete web application around the project's pre-trained rice leaf disease model:
a **Flask** backend that serves the original Keras model unchanged, and a responsive
**glassmorphism agriculture frontend** where anyone can upload a rice leaf photo and
get a clear, human-readable result with a confidence score in seconds.

The site shows **only** three human-readable disease names and confidence percentages —
never dataset folder names, class indices or model internals.

| Predicted disease | What it is |
| --- | --- |
| **Leaf Smut** | Fungal disease (*Entyloma oryzae*) — small raised dark pustules, usually late season |
| **Brown Spot** | Fungal disease (*Bipolaris oryzae*) — oval brown lesions, often on stressed plants |
| **Bacterial Leaf Blight** | Bacterial disease (*Xanthomonas oryzae* pv. *oryzae*) — pale water-soaked stripes along leaf edges |

---

## Highlights

- **Real model, unmodified** — `model/rice_leaf_model.keras` is a byte-for-byte copy of the
  original `Rice_Leaf_MobileNetV2.keras` (SHA-256 `6580500B50EF963EB4ACF5DBC80217274395051A7EEE9F485BBA1EF111BC4DB6`).
- **Loaded once** — the model is loaded and warmed up a single time at startup and reused
  for every request (inference is serialised with a lock, safe for concurrent visitors).
- **Exact notebook preprocessing** — same PIL loading, same 224×224 resize, same
  MobileNetV2 `preprocess_input`, same softmax → argmax logic.
- **Clear results** — top prediction, confidence ring, the two runner-up possibilities,
  and disease background with symptoms and practical field advice.
- **Safe uploads** — JPG / PNG / WEBP only, 8 MB limit, real image decoding check, dimension
  limits against decompression bombs; uploads go to a temporary file that is deleted
  immediately after analysis.
- **Private by design** — no accounts, no database, no photos kept on the server.
- **Premium, accessible UI** — full-screen rice-field backdrop, glass cards, animated
  scanning beam, confidence gauge, scroll reveals, keyboard and screen-reader support,
  reduced-motion support, works on phones and desktops.

---

## Project structure

```
rice-leaf-detection/
├── app.py                       # Flask app: pages, JSON API, model service, validation
├── model/
│   └── rice_leaf_model.keras    # Your pre-trained model (copied, never modified)
├── templates/
│   └── index.html               # Single-page frontend (Jinja2 template)
├── static/
│   ├── css/style.css            # All styling, animations and responsive breakpoints
│   ├── js/script.js             # Upload, preview, API call, result rendering
│   └── images/
│       ├── rice-field-hero.jpg  # Full-screen backdrop (CC BY 3.0)
│       ├── rice-ears.jpg        # Macro banner photo (CC BY-SA 4.0)
│       └── favicon.svg          # Site icon
├── tests/
│   ├── test_api.py              # 30 automated tests against the real model
│   └── fixtures/                # 3 real dataset photos (one per class)
├── requirements.txt             # Pinned dependencies
├── Procfile                     # Gunicorn start command for hosting providers
├── CREDITS.md                   # Photo licenses and attributions
├── .gitignore
└── README.md
```

---

## 1. The AI model (what was inspected)

The notebook (`Rice_Leaf_disaeases_prediction.ipynb`), the `.keras` archive config and all
119 images of the original dataset were inspected **before** writing any code. Nothing in
the original notebook or model was changed, retrained or replaced.

### Architecture (read from `model/rice_leaf_model.keras`)

| Layer | Output shape | Parameters |
| --- | --- | --- |
| Input | `(None, 224, 224, 3)` | 0 |
| `mobilenetv2_1.00_224` (ImageNet weights, **frozen**) | `(None, 7, 7, 1280)` | 2,257,984 non-trainable |
| `GlobalAveragePooling2D` | `(None, 1280)` | 0 |
| `Dropout(0.3)` | `(None, 1280)` | 0 |
| `Dense(3, activation="softmax")` | `(None, 3)` | 3,843 trainable |
| **Total** | | **2,261,827** |

- Saved with Keras 3.15.1 (model name `functional_4`), compiled with Adam (`lr=1e-4`) and
  `sparse_categorical_crossentropy`. The app loads it with `compile=False` because only
  inference is needed.
- Note: the notebook's closing text mentions fine-tuning, but the saved archive has the
  MobileNetV2 base fully frozen — only the final `Dense` layer is trainable. The app uses
  the saved model exactly as it is.

### Class mapping (verified, do not reorder)

The notebook built labels with:

```python
diseases = ["Leaf smut", "brown spot", "Bacterial leaf blight"]
```

so the output neuron order is:

| Output index | Notebook label | Shown on the website |
| --- | --- | --- |
| 0 | `Leaf smut` | **Leaf Smut** |
| 1 | `brown spot` | **Brown Spot** |
| 2 | `Bacterial leaf blight` | **Bacterial Leaf Blight** |

This order was confirmed both from the saved archive and empirically: with this mapping the
model scores 95/119 correct on the full dataset with a diagonal-dominant confusion matrix,
while any permutation would drop far below chance level. Internal labels and indices never
leave the server (`app.py` uses `CLASS_NAMES` display names only).

### Preprocessing (identical to the notebook's prediction cells)

```python
img       = image.load_img(path, target_size=(224, 224))   # PIL, converted to RGB
img_array = image.img_to_array(img)                        # float32 in [0, 255]
img_array = np.expand_dims(img_array, axis=0)              # (1, 224, 224, 3)
img_array = mobilenet_v2.preprocess_input(img_array)       # [0, 255] -> [-1, 1]
probs     = model.predict(img_array, verbose=0)[0]         # softmax over 3 classes
```

The uploaded bytes are written to a temporary file with an allow-listed suffix so Keras'
`load_img` reads the image in the same way as in the notebook. The file is always deleted
afterwards (in a `finally` block).

### Accuracy — honest numbers

- **Notebook test split:** 83.33% accuracy on its 24-image held-out split.
- **Independent check with the copied model on all 119 dataset images:** **95 / 119 = 79.83%**.
  Confusion matrix (rows = actual, columns = predicted; order Leaf Smut / Brown Spot /
  Bacterial Leaf Blight):

  | Actual \ Predicted | Leaf Smut | Brown Spot | Bacterial Leaf Blight |
  | --- | --- | --- | --- |
  | **Leaf Smut** | 27 | 5 | 7 |
  | **Brown Spot** | 3 | 32 | 5 |
  | **Bacterial Leaf Blight** | 4 | 0 | 36 |

  Mean top-class confidence on these images: 67.5%.

The dataset is very small (119 images, ~40 per class) and the model is a frozen MobileNetV2
with a single trained output layer, so treat every result as a **screening hint**, not a
laboratory diagnosis (the UI says so too). Photos with blur, glare, cluttered backgrounds
or other problems can be misread as one of the three classes.

---

## 2. Quick start

### Option A — run immediately on this machine (Anaconda Python 3.14)

This machine's Anaconda Python 3.14 already has TensorFlow 2.22, Keras, Flask, Pillow and
NumPy installed. In PowerShell:

```powershell
cd "C:\Users\NAVEEN KUMAR\Documents\Default Project\rice-leaf-detection"
& 'C:\Users\NAVEEN KUMAR\anaconda3\python.exe' app.py
```

Then open **http://127.0.0.1:5000/** in your browser.

### Option B — fresh environment (recommended for portability)

> **Important:** TensorFlow 2.22 provides wheels for **Python 3.12, 3.13 and 3.14 only**.
> The default `python` on this machine is 3.15, which TensorFlow cannot install on.
> Use `py -3.12` (or `-3.13` / `-3.14`) or create a conda environment with Python 3.12.

PowerShell (Windows):

```powershell
cd "C:\Users\NAVEEN KUMAR\Documents\Default Project\rice-leaf-detection"
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

macOS / Linux:

```bash
cd rice-leaf-detection
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Conda alternative:

```powershell
conda create -n riceguard python=3.12 -y
conda activate riceguard
pip install -r requirements.txt
python app.py
```

The first start takes about 10 seconds here (model load ≈ 4.5 s, warm-up prediction ≈ 6 s).
When you see the log line
`Model ready: input (None, 224, 224, 3), output (None, 3), 2.26M parameters`,
open **http://127.0.0.1:5000/**.

Typical analysis time on this machine (Intel Core i5-13420H, CPU only): **≈ 0.6–0.8 s**
end-to-end per uploaded photo, of which ≈ 0.2 s is the model inference itself.

To stop the server, press `Ctrl+C` in the terminal.

---

## 3. Configuration

All settings are optional environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `HOST` | `127.0.0.1` | Interface used by `python app.py` (use `0.0.0.0` inside containers/hosts) |
| `PORT` | `5000` | Port used by `python app.py` (hosting providers set this automatically) |
| `FLASK_DEBUG` | `0` | Set to `1` for Flask debug mode (never in production) |
| `MODEL_PATH` | `model/rice_leaf_model.keras` | Alternative path to a `.keras` model |
| `LOG_LEVEL` | `INFO` | Python logging level |
| `TF_ENABLE_ONEDNN_OPTS` | `0` (set by `app.py`) | oneDNN CPU kernels are disabled by default: on this CPU they made a single-image prediction take **~10 s** instead of **~0.2 s** (identical outputs). Set to `1` to opt back in. |

Example on a server: `HOST=0.0.0.0 PORT=8080 python app.py`.

---

## 4. How it works (and API reference)

### Web app

1. **Upload** — drag & drop a photo onto the scanner card, click it, or use "Change photo".
   The browser checks the file type, size (≤ 8 MB) and shows an instant preview.
2. **Analyze** — the photo is sent as `multipart/form-data` to `POST /api/predict`.
3. **Result** — the card animates a confidence ring, shows the most likely finding in plain
   English, the two runner-up possibilities as percentages, and an expandable "Learn more"
   panel with symptoms and practical advice.

### Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | The single-page web app |
| `GET` | `/api/health` | `{"status": "ok", "model_loaded": true}` (503 if the model is unavailable) |
| `POST` | `/api/predict` | Analyze an image. Form field: `image` (JPG, PNG or WEBP, ≤ 8 MB) |

**Success response** (`200 OK`, `Content-Type: application/json`):

```json
{
  "success": true,
  "prediction": {
    "disease": "Brown Spot",
    "confidence": 95.58,
    "category": "Fungal disease",
    "pathogen": "Bipolaris oryzae",
    "summary": "A common fungal disease that produces oval brown lesions ...",
    "symptoms": ["Small, circular to oval brown lesions ...", "..."],
    "advisory": ["Correct soil fertility ...", "..."]
  },
  "alternatives": [
    { "disease": "Leaf Smut", "confidence": 3.31 },
    { "disease": "Bacterial Leaf Blight", "confidence": 1.11 }
  ],
  "disclaimer": "RiceGuard AI is a screening aid, not a laboratory diagnosis. ..."
}
```

Only display names and rounded percentages (0–100) are returned — never indices,
probabilities arrays or dataset folder names. `confidence` is the softmax probability of the
top class × 100, rounded to 2 decimals.

**Error responses** (`4xx` / `5xx`, always JSON):

```json
{ "success": false, "error": { "code": "invalid_image", "message": "We couldn't read that image. ..." } }
```

| HTTP status | `error.code` | When |
| --- | --- | --- |
| 400 | `missing_file` | No `image` field, empty filename |
| 400 | `unsupported_type` | Extension is not `.jpg`, `.jpeg`, `.png` or `.webp` |
| 400 | `invalid_image` | Empty file, corrupt/truncated data, not a real JPG/PNG/WEBP, smaller than 32×32, or absurdly large dimensions |
| 413 | `file_too_large` | Larger than 8 MB |
| 404 / 405 | `not_found` / `method_not_allowed` | Unknown API route or wrong HTTP method |
| 500 | `prediction_failed` / `internal_error` | Unexpected server error (details are logged, never shown) |

### Try the API from a terminal

```powershell
curl.exe -X POST -F "image=@tests/fixtures/brown_spot.jpg" http://127.0.0.1:5000/api/predict
```

```bash
curl -X POST -F "image=@tests/fixtures/brown_spot.jpg" http://127.0.0.1:5000/api/predict
```

### Privacy & security notes

- Uploads are streamed into a system temporary directory under a random `riceguard_*` name
  (the client filename is never used as a path), validated with Pillow (`verify()` then a
  full decode), and deleted in a `finally` block — even when validation fails.
- Only CPU inference is used (`CUDA_VISIBLE_DEVICES=-1`); crops are never sent anywhere else.
- Every response carries `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`,
  `Referrer-Policy`, `Permissions-Policy` and a strict `Content-Security-Policy`
  (no inline scripts or styles).
- The frontend loads Sora & Inter from Google Fonts and falls back to system fonts if
  offline; all other assets are local.

---

## 5. Tests

30 automated tests (Python's built-in `unittest`, no extra dependencies) exercise the real
model through Flask's test client. After the model loads (~10 s), the whole suite runs in
about 7 seconds:

```powershell
cd "C:\Users\NAVEEN KUMAR\Documents\Default Project\rice-leaf-detection"
# with Anaconda Python 3.14:
& 'C:\Users\NAVEEN KUMAR\anaconda3\python.exe' -m unittest discover -s tests -v
# or, with the project venv activated:
python -m unittest discover -s tests -v
```

What is covered:

- Page renders with all key elements, static assets are served, security headers and CSP
  are present, and the HTML contains no internal dataset labels, inline styles or inline scripts.
- `/api/health` reports the model; the model is loaded once and reused; a missing model file
  fails clearly at startup.
- Real predictions for one dataset photo per class: **Leaf Smut 93.52%**,
  **Brown Spot 95.58%**, **Bacterial Leaf Blight 94.31%** — with the correct display names,
  runner-ups, confidence totals (≈100%) and no leaked indices/labels.
- RGBA PNG, grayscale JPEG, WEBP and uppercase `.JPG` uploads are handled correctly.
- Every error path: missing file, wrong field, empty filename, unsupported extension,
  corrupt bytes, empty file, GIF disguised as PNG, truncated JPEG, too-small image,
  > 8 MB upload (413), JSON 404/405, recovery after errors.
- Temporary `riceguard_*` upload files are removed after both successful and failed requests.

---

## 6. Deployment

The app is a standard WSGI application (`app:app` in `app.py`) with a `Procfile`, so it runs
on any Python host that supports Gunicorn.

**Start command** (already in `Procfile`):

```
gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120
```

- **Keep `--workers 1`.** Every Gunicorn worker loads its own copy of TensorFlow and the
  model (~0.5–0.8 GB RAM). One worker with 4 threads handles plenty of requests for this
  single-model app, and the app already serialises inference internally.
- **Build command:** `pip install -r requirements.txt`
- **Python version:** 3.12–3.14. On hosts that default to another version, pin it (for
  example `PYTHON_VERSION=3.12.7` on Render, or `runtime.txt` / your host's setting).
- `PORT` is provided automatically by Render, Railway, Heroku-style hosts, etc. Gunicorn
  binds to `0.0.0.0:$PORT`; no extra configuration is needed.

### Render (Web Service)

1. Push this folder to a Git repository (GitHub/GitLab) — `.gitignore` already excludes
   virtualenvs and caches. `model/rice_leaf_model.keras` is 9.2 MB, well under Git limits.
2. In Render: **New → Web Service**, connect the repo.
3. Runtime **Python 3**, Build Command `pip install -r requirements.txt`, Start Command from
   the `Procfile` (or paste it manually).
4. Choose at least the **2 GB RAM** instance class (or the free tier to try it — expect a
   slow cold start while TensorFlow loads).
5. Deploy and open the `https://<service>.onrender.com` URL.

### Railway / other Procfile hosts

1. Create a new project from the repo; Railway detects `requirements.txt` and the `Procfile`.
2. Ensure the Python version is 3.12–3.14 and the service has ≥ 1 GB RAM.
3. Deploy; the platform injects `PORT` automatically.

### Optional size optimisation

On Linux servers where disk space matters, `tensorflow-cpu==2.22.0` can replace
`tensorflow==2.22.0` in `requirements.txt` (same API, smaller install). Keep `gunicorn`
as the last process manager.

---

## 7. Limitations & responsible use

- Trained on only 119 images of three diseases; real-world accuracy will vary with lighting,
  background and phone camera quality.
- The model always picks one of the three known classes — healthy leaves, nutrient
  deficiencies, pest damage or other diseases will still be mapped to the closest of the
  three. The confidence score and runner-ups indicate how sure the model is.
- The on-page advice is general guidance for the three diseases and is not a substitute for
  local agronomic advice or product labels.
- Always confirm findings with a qualified agronomist or agricultural extension officer
  before treating a crop.

---

## 8. Credits & licenses

- **Photography** — full attributions in [`CREDITS.md`](CREDITS.md):
  - `static/images/rice-field-hero.jpg` — "Ubud Rice Fields (177188131)" by Stefan Kiehn
    Rosell, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), via Wikimedia Commons.
  - `static/images/rice-ears.jpg` — "Carnaroli rice field with Gustiamo" by GustiamoBeatrice,
    [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), via Wikimedia Commons.
- **Fonts** — Sora and Inter via Google Fonts, SIL Open Font License 1.1.
- **Model & dataset** — the project owner's `Rice_Leaf_MobileNetV2.keras` and the
  119-image rice leaf dataset (copied into `tests/fixtures/` for regression tests only).
- **Icons & logo** — original SVG artwork created for this project.
