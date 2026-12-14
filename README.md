# MarsLens

A Mars orbital terrain image classifier trained on the NASA/JPL HiRISE labeled landmarks dataset (v3.2), paired with a zero-backend Vue 3 + TypeScript + ONNX Runtime Web static application that runs inference and 49-patch occlusion sensitivity locally in the browser.

## Repository Structure

```text
marslens/
├── cnn/
│   ├── 01_data_exploration.ipynb        # Official split & class distribution exploration
│   ├── 02_train_model.ipynb             # MobileNetV2 + 6-layer dense head training (PyTorch CUDA)
│   ├── 03_evaluate_explain_export.ipynb # Test evaluation, Grad-CAM, ONNX export, parity check
│   ├── occlusion.py                     # Batched 49-patch occlusion sensitivity helper
│   └── src/                             # Python data, model, training, and export modules
├── documents/
│   └── TEST_REPORT.md                   # Unit, parity, and Playwright E2E test report
├── frontend/
│   ├── public/
│   │   ├── model/
│   │   │   ├── marslens.onnx            # Exported FP32 ONNX model (9.957 MB)
│   │   │   ├── labels.json              # 8 class definitions & [-1, 1] normalization config
│   │   │   └── metrics.json             # Held-out test set evaluation metrics
│   │   └── samples/                     # 24 held-out test JPEGs (3 per class) + samples.json
│   ├── src/
│   │   ├── components/                  # ClassifyView, ModelView, FieldGuideView, AboutView
│   │   ├── composables/                 # useMarsLensData, useTheme
│   │   ├── services/                    # modelService.ts (onnxruntime-web), preprocess.ts
│   │   └── types/                       # TypeScript interfaces
│   ├── tests/                           # Playwright E2E & 24-sample browser parity specs
│   ├── playwright.config.ts
│   └── vercel.json                      # SPA rewrites + .onnx / .wasm headers
├── DEPLOYMENT.md                        # Step-by-step Vercel deployment guide
└── requirements.txt                     # Python training/export dependencies
```

## Local Setup & Run Commands (Windows 11)

### 1. Frontend (Browser Inference App)

```powershell
cd frontend
npm install
npm run dev
```

Open the local Vite URL printed in the terminal (default `http://localhost:5173`).

### 2. Production Build & Preview

```powershell
cd frontend
npm run build
npm run preview
```

### 3. Tests

```powershell
cd frontend
npm test          # Vitest unit tests (src/services/preprocess.test.ts)
npx playwright test   # Playwright E2E + 24-sample Browser ONNX vs PyTorch parity
```

### 4. Python Training & Export Environment (Optional)

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Training and evaluation notebooks live under `cnn/` and run natively on Windows 11 with PyTorch CUDA.

## Held-Out Test Set Results

All metrics below are read verbatim from `frontend/public/model/metrics.json` (evaluated once on the official `test` split of `labels-map-proj-v3_2_train_val_test.txt`, `n_test = 1793`, trained on `2026-12-14T06:22:57.945966+00:00`).

- **Primary Metric — Macro-F1:** `0.5103` (51.03%)
- **Overall Accuracy:** `0.7702` (77.02%)

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| `other` | 0.9492 | 0.7814 | 0.8571 | 1482 |
| `crater` | 0.4640 | 0.6517 | 0.5421 | 89 |
| `dark dune` | 0.6593 | 0.9091 | 0.7643 | 66 |
| `slope streak` | 0.2222 | 0.8571 | 0.3529 | 49 |
| `bright dune` | 0.3137 | 1.0000 | 0.4776 | 16 |
| `impact ejecta` | 0.0615 | 0.5714 | 0.1111 | 7 |
| `swiss cheese` | 0.8750 | 1.0000 | 0.9333 | 42 |
| `spider` | 0.2500 | 0.0238 | 0.0435 | 42 |

## Limitations

- **Severe class imbalance:** The `other` class accounts for 1,482 of 1,793 test crops (82.7%). Rare classes such as `impact ejecta` (support = 7, F1 = 0.1111) and `spider` (support = 42, recall = 0.0238, F1 = 0.0435) have low precision/recall despite balanced class weights.
- **Official split leakage prevention:** The dataset contains rotated/flipped copies of the same crop; all training, validation, and test evaluations strictly use `labels-map-proj-v3_2_train_val_test.txt` (never random splits).
- **JPEG re-compression sensitivity on exported thumbnails:** `export_frontend_bundle` recorded `probs` in `samples.json` from the original dataset images before saving `sample_00.jpg`–`sample_23.jpg` as 224×224 JPEGs (`quality=92`). On the exact saved JPEG bytes, Browser ONNX matches PyTorch (`marslens.pt`) to `< 5e-6`, whereas comparing against the pre-recompression `samples.json` probabilities shows up to `0.1478` shift due to lossy JPEG re-encoding.
- **Domain scope:** Trained exclusively on grayscale HiRISE 224×224 orbital crops; out-of-domain photos or non-orbital Mars rover images are not valid inputs.

## Dataset & Paper Citations

- **Dataset:** Doran, G., Lu, S., Mandrake, L., & Wagstaff, K. (2020). *Mars orbital image (HiRISE) labeled data set version 3.2* [Data set]. Zenodo / NASA PDS Imaging Atlas. DOI: [`10.5281/zenodo.4002935`](https://doi.org/10.5281/zenodo.4002935)
- **Reference Paper:** Wagstaff, K. L., Lu, Y., Stanboli, A., Grimes, K., Gowda, T., & Padams, J. (2018). *Deep Mars: CNN Classification of Mars Imagery for the PDS Imaging Atlas*. Proceedings of the AAAI Conference on Artificial Intelligence, 32(1).
