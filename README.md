# TileVision AI

**Visual inspection of magnetic tiles with PyTorch, FastAPI and React.**

TileVision AI helps an operator review a photograph, compare three candidate labels, and inspect which regions influenced the classifier. It stores the model output separately from the operator's assessment. The web interface is in French.

[Scientific report source](docs/rapport.html) · [Presentation source](scripts/slides.py) · [Demonstration guide](docs/script_video_demo.md) · [Test-set audit](results/audit.json)

![TileVision AI home page with an interactive comparison of a tile and its Grad-CAM overlay](docs/screenshots/01-home.png)

## Why critical recall matters

Normal surfaces account for 143 of the 202 test images. A network that calls every surface normal reaches 70.79% accuracy while missing every critical defect. That is exactly what happened with the baseline. We therefore report critical recall and macro-F1 alongside accuracy.

This educational prototype supports human review. Its severity categories are a project assumption, and its predictions cannot certify industrial compliance.

## Operator workflow

1. **Home** introduces the three target classes with real test photographs. The demonstration overlay is generated offline and opening the page never adds an inspection.
2. **Inspection** accepts a dropped file, a file picker selection or a bundled sample. The browser checks the extension, MIME type and size. The server also decodes the image.
3. **Results** shows the three ranked softmax scores, a chart, separate inference and processing durations, an interpretation and an original/Grad-CAM slider. An operator can confirm or correct the result and export one record.
4. **Dashboard** counts recorded predictions by class and active day and reports mean processing time. It starts empty. Repeated inspections count separately.
5. **History** searches filenames, filters by predicted class and inclusive dates, opens saved results and exports the filtered collection across pages.
6. **Model** explains the architectures, training curves, class mapping, confusion matrices and limitations.

| Inspection | Prediction and explanation |
| --- | --- |
| ![Image preview](docs/screenshots/02-inspection.png) | ![A real critical prediction](docs/screenshots/03-results.png) |
| **Recorded activity** | **Searchable history** |
| ![Dashboard](docs/screenshots/04-dashboard.png) | ![History](docs/screenshots/05-history.png) |

[Model page](docs/screenshots/06-model.png) · [Actual corrupt image rejection](docs/screenshots/07-error.png) · [Phone layout](docs/screenshots/home-390.png) · [Tablet layout](docs/screenshots/home-820.png)

These captures come from Chromium running the production bundle with a temporary database and the actual model. The browser harness delivers requests to FastAPI through an in-process ASGI client, so the screenshots do not measure network performance.

## Architecture

```mermaid
flowchart LR
  U[Operator] --> UI[React + TypeScript]
  UI -->|Multipart image or JSON| P[Vite proxy or Nginx]
  P --> API[FastAPI]
  API --> V[Validation and RGB preprocessing]
  V --> M[PyTorch ResNet-18]
  M --> G[Scores and Grad-CAM]
  G --> API
  API <-->|Inspections and feedback| DB[(SQLite)]
  API -->|JSON, PNG or CSV| UI
  T[Training and evaluation] --> C[Checkpoints and metrics]
  C -->|Load once at startup| API
```

| Layer | Tools |
| --- | --- |
| Web | React 18, TypeScript, Vite, Recharts and Lucide |
| HTTP and storage | Python 3.12, FastAPI, Pydantic, Uvicorn, SQLite |
| Learning | PyTorch, Torchvision, Pillow, scikit-learn, KaggleHub |
| Quality | Pytest, Vitest, Oxlint, Playwright, GitHub Actions |
| Packaging | Docker Compose, Nginx, npm lockfile |

## Run locally

### Prerequisites

Use Python 3.12, Node.js 24 with npm, and Git. CPU inference works without a GPU. The checkpoints and samples are included. Serving the application requires neither Kaggle credentials nor an ImageNet download.

Clone the repository or open an existing checkout. Run the commands below from the project root.

```bash
git clone https://github.com/ImaneMekkaoui1/Industrial-Anomaly-Detection.git
cd Industrial-Anomaly-Detection
```

### Install

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
npm --prefix frontend ci
```

Windows PowerShell users can activate the environment with `.venv\Scripts\Activate.ps1`. The full requirements include training and documentation dependencies. Use `backend/requirements.txt` for the API alone.

### Start the API

```bash
source .venv/bin/activate
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Open [health](http://127.0.0.1:8000/health) and check that `model_loaded` is true. [Swagger UI](http://127.0.0.1:8000/docs) exposes the request and response schemas.

### Start React in another terminal

```bash
npm --prefix frontend run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

Open [TileVision AI](http://127.0.0.1:5173). Select a sample, launch the inspection and inspect its saved result. Try `exemple_2.jpg` for a normal tile, `exemple_3.jpg` for an uneven surface and `exemple_1.jpg` for a break.

### Docker Compose option

With the Docker engine running, execute `docker compose up --build`. The web app and API use the same ports as above. Nginx forwards `/api/` requests to the backend container. SQLite uses the named volume `inspections`, separate from the native database. Stop with `docker compose down`. Compose configuration was validated locally. Container startup still requires verification on a running Docker engine.

### Configuration and persistence

See [.env.example](.env.example). Export variables in the process environment before startup. Vite also reads `frontend/.env.local` at development or build time.

| Variable | Default | Purpose |
| --- | --- | --- |
| DATABASE_PATH | results/predictions.db | SQLite file created automatically |
| MODEL_PATH | models/best_model.pth | Trusted checkpoint |
| MAPPING_PATH / METRICS_PATH | models/class_mapping.json / models/metrics.json | Labels and recorded experiment |
| INFERENCE_DEVICE | cpu | PyTorch device |
| CORS_ORIGINS | localhost and 127.0.0.1 on port 5173 over HTTP | Comma-separated browser origins |
| VITE_API_URL | /api | Frontend API root without a trailing slash |

The API retains a PNG preview, optional Grad-CAM, filename, scores, timing and operator feedback. The existing predictions table is preserved. A separate table adds images to new records. Older rows may have no image. Local databases, uploads, environment files and build directories are excluded from version control. The application is designed for a trusted local workstation and has no user authentication.

## Dataset and scientific protocol

[Magnetic Tile Surface Defects on Kaggle](https://www.kaggle.com/datasets/alex000kim/magnetic-tile-surface-defects) provides 1,344 surface photographs in six folders. We excluded all 1,344 PNG segmentation masks. The source categories describe appearance. **The team defined the following severity mapping for this exercise.** It has not been validated against measured part strength or a production inspection standard.

| Target | Source folders | Train | Validation | Test | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| `etat_normal` | MT_Free | 666 | 143 | 143 | 952 |
| `defaut_superficiel` | MT_Blowhole, MT_Fray, MT_Uneven | 174 | 38 | 38 | 250 |
| `defaut_critique` | MT_Crack, MT_Break | 100 | 21 | 21 | 142 |
| **Total** | **6 categories** | **940** | **202** | **202** | **1,344** |

The split uses two stratified draws on the original six categories with seed 42. [The manifest](results/split.csv) records filenames, source classes, targets, MD5 fingerprints and partitions. Exact duplicates were checked before splitting. This does not rule out closely related views of one part.

### Deep learning methodology

- **Shared input path.** Convert to RGB, resize directly to 224 × 224 with bilinear interpolation, scale to [0, 1], and standardize with ImageNet means (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225). Training alone adds horizontal and vertical flips, ±15° rotation and brightness and contrast changes up to 15%.
- **BaselineCNN.** Three convolution blocks with 32, 64 and 128 channels, global average pooling and a dense classifier. Adam, learning rate 0.001, unweighted cross-entropy, 16 epochs.
- **ResNet-18.** ImageNet initialization, a 128-unit head and dropout of 0.4 and 0.3. Four warm-up epochs precede 20 fine-tuning epochs with AdamW, learning rates of 0.00015 and 0.0005 for the backbone and head, cosine decay and gradient clipping. Class weights of 0.4705, 1.8008 and 3.1333 come from training only. Label smoothing is 0.03.
- **Selection.** Batch size 32. The improved model reached its best validation macro-F1 of 0.9621 at epoch 21. Ties use critical recall and then loss. No test sample is used to choose the checkpoint.

### Reproduce the evaluation

The original training run used PyTorch 2.16 on MPS. The CPU replay used PyTorch 2.15 and Torchvision 0.29.2 on Python 3.12. [Training metadata](models/metrics.json) and [replay metrics with checkpoint SHA-256 digests](results/audit.json) are separate.

```bash
python -m scripts.evaluate
```

The script looks for `data/magnetic-tile-surface-defects/MT_*/Imgs`, the local KaggleHub cache or the version 1 download. Supply `--data-dir /path/to/dataset` to use an existing directory containing the six `MT_*` folders. Follow Kaggle's access instructions if authentication is requested. The script checks the manifest and compares recomputed classification metrics against both checkpoints and the saved JSON. It also exports misclassified images and Grad-CAM overlays.

For a fresh training experiment, use a separate working copy because training replaces the checkpoints, samples, plots and metrics. The first run needs pretrained ImageNet weights in cache or network access.

```bash
python train.py --batch-size 32 --baseline-epochs 16 --warmup-epochs 4 --finetune-epochs 20
jupyter notebook notebooks/entrainement_evaluation.ipynb
```

## Test-set performance

| Model | Accuracy | Macro-F1 | Critical recall | Critical precision | Mean CPU inference¹ |
| --- | ---: | ---: | ---: | ---: | ---: |
| BaselineCNN | 70.79% | 0.2763 | 0.00% | 0.00% | 3.98 ms |
| ResNet-18 | 97.52% | 0.9573 | 90.48% | 95.00% | 10.93 ms |

¹ Original model-only benchmark. The UI reports the current inference time and processing duration separately. [Comparison CSV](results/comparison.csv) · [Learning curves](results/training_curves.png).

![Confusion matrices on the same 202 images](results/confusion_matrix.png)

The unweighted baseline predicted the majority label in all 202 cases. Normal tiles dominate the training set. Averaging spatial features may also suppress small local cues. The comparison changes architecture, initialization and loss together, so it cannot establish which change caused the gain.

ResNet-18 got 197 cases right. It classified two superficial defects as normal, one as critical, and **two critical breaks as normal**. A critical recall of 19/21 leaves substantial uncertainty about performance on another production line.

## Explainability and failure analysis

Grad-CAM weights the last residual block's features by the spatial mean of the predicted logit's gradients. The colored overlay highlights features supporting that prediction. It does not trace defect boundaries or demonstrate physical causality.

| Critical test image | Grad-CAM for the incorrect normal prediction | Normal score |
| --- | --- | ---: |
| ![Break A](results/errors/exp1_num_98080.jpg) | ![Grad-CAM A](results/errors/exp1_num_98080.png) | 79.54% |
| ![Break B](results/errors/exp3_num_116981.jpg) | ![Grad-CAM B](results/errors/exp3_num_116981.png) | 76.96% |

The [full error gallery](results/errors/) covers all five mistakes. The 85% review flag is a UI heuristic. Softmax scores are uncalibrated. Human review remains necessary even for high scores.

## HTTP API

| Method | Path | Result |
| --- | --- | --- |
| GET | /health | Server and model availability |
| GET | /model-info | Architecture, limitations, preprocessing, metrics and class definitions |
| POST | /predict | Multipart `file`, optional `include_gradcam=false`, saved prediction and ID |
| GET | /history | Paginated summaries with `q`, `label`, `start`, `end`, `limit`, `offset` |
| GET | /history/{id} | Detail with stored images when available |
| PUT | /history/{id}/feedback | `status`, optional `comment` and required `true_class` for an incorrect prediction |
| GET | /stats | Counts, active days and average processing duration |
| GET | /export.csv | All filtered records or a single `id` |
| GET | /assets/{name} | Allowlisted examples, plots and reference overlay |

```bash
curl -F 'file=@samples/exemple_1.jpg' 'http://127.0.0.1:8000/predict?include_gradcam=false'
curl 'http://127.0.0.1:8000/history?label=defaut_critique&limit=10'
```

Supported files are JPEG, PNG, WebP, BMP and TIFF up to 10 MiB, 12 megapixels and 8,192 pixels per side. Validation errors return JSON with a `detail` field. Typical codes are 400 for unreadable data, 415 for incompatible formats, 422 for missing fields, 404 for unknown records and 500 for unavailable inference.

## Repository map

```text
backend/        ASGI entry point, routes, schemas, inference, transforms and SQLite
frontend/       React pages, shared components, typed API client and Vitest cases
models/         Two checkpoints, label mapping and training metrics
notebooks/      Training and evaluation notebook
scripts/        Evaluation, Chromium integration, report and slide generators
tests/          FastAPI regression and persistence tests
samples/        Three real test images
results/        Split manifest, evaluation audit, plots and error gallery
docs/           React screenshots, editable report source and video guide
.github/        Automated quality checks
```

## Verification

Run from the repository root with the Python environment active.

```bash
python -m pytest -q
npm --prefix frontend run lint
npm --prefix frontend run typecheck
npm --prefix frontend test
npm --prefix frontend run build
python -m playwright install chromium
python -m scripts.browser
docker compose config --quiet
```

The browser checks the built React application, the real PyTorch models, temporary SQLite data, CSV downloads, invalid files, connection failures and responsive layouts. Use `python -m scripts.browser --screenshots` to refresh the captures. The [CI workflow](.github/workflows/checks.yml) also starts Uvicorn and Vite for a live proxy smoke test. A workflow definition alone does not establish a passing CI run.

## Documentation and demonstration

The React interface, [French report](docs/rapport.html) and [slide generator](scripts/slides.py) share the [light theme](frontend/src/styles/theme.css). The web interface and PDF use local [Inter fonts](frontend/src/styles/fonts). Install the supplied fonts on the computer used to present the slides to avoid font substitution in PowerPoint.

After installing the Python dependencies and Playwright Chromium, run both generators from the repository root. They use the committed screenshots, metrics and Grad-CAM images. No training run is required.

```bash
python -m scripts.report
python -m scripts.slides
```

The outputs are `rapport.pdf` (11 pages) and `presentation.pptx` (10 slides with editable labels, bars and confusion matrices). Git ignores both generated files. The [French 2:35 recording guide](docs/script_video_demo.md) includes the narration and a real HTTP 400 example. A screen recording is still pending.

## Limitations and future work

The data cover a narrow range of materials and lighting conditions. Resizing may obscure thin cracks. Useful next experiments include independent production lots, severity labels reviewed by domain specialists, probability calibration on validation data and segmentation using the excluded masks. A shared deployment would also need access controls and a retention policy for photographs and feedback.

## Team

Master in Distributed Systems and Artificial Intelligence (SDIA) · Deep Learning and Machine Learning integration project.

**Imane Mekkaoui · Yazid Essoktani · Ahmed Douyry**

## References and acknowledgements

- Huang, Qiu and Yuan. [Surface defect saliency of magnetic tile](https://doi.org/10.1007/s00371-018-1588-5). We thank the [dataset authors](https://github.com/abin24/Magnetic-tile-defect-datasets.) and the [Kaggle mirror maintainer](https://www.kaggle.com/datasets/alex000kim/magnetic-tile-surface-defects).
- He et al. [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385), CVPR 2016.
- Selvaraju et al. [Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization](https://arxiv.org/abs/1610.02391), ICCV 2017.
- Academic supervision by Prof. Asmae Ouhmida.
