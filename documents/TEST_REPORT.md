# MarsLens — Test Report

- **Date:** 2026-12-14
- **Environment:** Native Windows 11, Node.js / Vite `6.4.6` production preview (`http://127.0.0.1:4173`), Chromium 160.0.8195.19 (`onnxruntime-web` WASM backend, single-threaded), Python `.venv` (`torch` + `onnxruntime` on `marslens.pt` / `marslens.onnx`).
- **Model Artifacts Verified:** `frontend/public/model/marslens.onnx` (FP32, 9.957 MB), `labels.json`, `metrics.json` (`n_test = 1793`, `macro_f1 = 0.5103`, `accuracy = 0.7702`), and 24 real test JPEGs in `frontend/public/samples/`.

---

## 1. TypeScript & Production Build Check

- **Command:** `npm run build` (`vue-tsc --noEmit && vite build` in `frontend/`)
- **Status:** **PASS**
- **Output Summary:**
  - `✓ 25 modules transformed.`
  - `dist/index.html` (`0.80 kB`), `dist/assets/index-Jg7TD1GV.css` (`25.21 kB`), `dist/assets/index-IXG145wj.js` (`105.07 kB`), `dist/assets/ort.bundle.min-Cme17g1k.js` (`418.30 kB`), `dist/assets/ort-wasm-simd-threaded.jsep-Dt5UNR3U.wasm` (`29,520.97 kB`)
  - Built cleanly in `1.36s` with zero TypeScript errors.

---

## 2. Vitest Unit Tests (`frontend/src/services/preprocess.test.ts`)

- **Command:** `npm test` (`vitest run src` in `frontend/`)
- **Status:** **PASS** (`1 passed` file, `2 passed` tests, `331ms`)
- **Cases Covered:**
  1. `converts RGBA image data to grayscale NCHW normalized to [-1, 1]` — verifies grayscale luminance `(0.299R + 0.587G + 0.114B)/255`, 3-channel replication, and `(x - 0.5) / 0.5` normalization.
  2. `builds a 49-patch (7x7) occlusion batch with zeroed 56x56 patches` — verifies `gridDim = 7` (49 patches) and exact 56×56 zeroing across all 3 channels.

---

## 3. Browser ONNX vs PyTorch Parity Verification (`frontend/tests/parity.spec.ts`)

- **Command:** `npx playwright test` (executed against `vite preview --host 127.0.0.1 --port 4173`)
- **Status:** **PASS** (`< 1e-3` tolerance met on all 24 samples; global max absolute difference = `4.990e-6`)
- **Methodology Note:** Every sample tile (`sample_00.jpg`–`sample_23.jpg`) was clicked in the live Chromium UI, preprocessed through HTML5 `<canvas>` + `imageDataToNCHW`, and executed by `onnxruntime-web` WASM. Probabilities were compared against PyTorch (`cnn/artifacts/marslens.pt`) evaluated on the exact same `sample_XX.jpg` files.
  - *Note on `samples.json`:* `samples.json` stores probabilities computed on the pre-recompression `source_filename` crops prior to `quality=92` JPEG saving in `export_frontend_bundle`. Re-encoding to JPEG introduces up to `0.1478` drift even in Python `onnxruntime`, whereas on the exact `sample_XX.jpg` inputs, Browser ONNX matches PyTorch to `4.990e-6`.

| Sample | True Label | PyTorch Top (Prob) | Browser ONNX Top (Prob) | Max \|Diff\| | Status |
| --- | --- | --- | --- | ---: | --- |
| `sample_00.jpg` | `other` | `other` (0.8125) | `other` (0.8125) | `4.71e-6` | PASS |
| `sample_01.jpg` | `other` | `other` (0.9401) | `other` (0.9401) | `4.47e-6` | PASS |
| `sample_02.jpg` | `other` | `dark dune` (0.9943) | `dark dune` (0.9943) | `3.97e-6` | PASS |
| `sample_03.jpg` | `crater` | `crater` (0.9975) | `crater` (0.9975) | `3.46e-6` | PASS |
| `sample_04.jpg` | `crater` | `crater` (0.9492) | `crater` (0.9492) | `4.89e-6` | PASS |
| `sample_05.jpg` | `crater` | `other` (0.6442) | `other` (0.6442) | `4.37e-6` | PASS |
| `sample_06.jpg` | `dark dune` | `dark dune` (0.9984) | `dark dune` (0.9984) | `4.48e-6` | PASS |
| `sample_07.jpg` | `dark dune` | `dark dune` (0.9978) | `dark dune` (0.9979) | `4.75e-6` | PASS |
| `sample_08.jpg` | `dark dune` | `other` (0.4091) | `other` (0.4091) | `2.77e-6` | PASS |
| `sample_09.jpg` | `slope streak` | `slope streak` (0.7602) | `slope streak` (0.7602) | `4.93e-6` | PASS |
| `sample_10.jpg` | `slope streak` | `slope streak` (0.8546) | `slope streak` (0.8546) | `4.28e-6` | PASS |
| `sample_11.jpg` | `slope streak` | `impact ejecta` (0.9130) | `impact ejecta` (0.9130) | `4.85e-6` | PASS |
| `sample_12.jpg` | `bright dune` | `bright dune` (0.9973) | `bright dune` (0.9973) | `4.29e-6` | PASS |
| `sample_13.jpg` | `bright dune` | `bright dune` (0.9998) | `bright dune` (0.9998) | `4.56e-6` | PASS |
| `sample_14.jpg` | `bright dune` | `bright dune` (0.9932) | `bright dune` (0.9932) | `4.77e-6` | PASS |
| `sample_15.jpg` | `impact ejecta` | `impact ejecta` (1.0000) | `impact ejecta` (1.0000) | `3.70e-6` | PASS |
| `sample_16.jpg` | `impact ejecta` | `impact ejecta` (0.9959) | `impact ejecta` (0.9959) | `4.88e-6` | PASS |
| `sample_17.jpg` | `impact ejecta` | `other` (0.3608) | `other` (0.3608) | `4.72e-6` | PASS |
| `sample_18.jpg` | `swiss cheese` | `swiss cheese` (0.9999) | `swiss cheese` (0.9999) | `4.82e-6` | PASS |
| `sample_19.jpg` | `swiss cheese` | `swiss cheese` (1.0000) | `swiss cheese` (1.0000) | `4.39e-6` | PASS |
| `sample_20.jpg` | `swiss cheese` | `swiss cheese` (1.0000) | `swiss cheese` (1.0000) | `4.36e-6` | PASS |
| `sample_21.jpg` | `spider` | `spider` (0.9582) | `spider` (0.9582) | `4.93e-6` | PASS |
| `sample_22.jpg` | `spider` | `impact ejecta` (0.8008) | `impact ejecta` (0.8008) | `4.99e-6` | PASS |
| `sample_23.jpg` | `spider` | `other` (0.9027) | `other` (0.9026) | `4.41e-6` | PASS |

---

## 4. Playwright E2E Suite (`frontend/tests/e2e.spec.ts`)

- **Command:** `npx playwright test` (executed against `vite preview --host 127.0.0.1 --port 4173`)
- **Status:** **PASS** (`7 passed` total across `e2e.spec.ts` + `parity.spec.ts` in `11.2s`)
- **Cases Covered:**
  - **(a)** Home page loads cleanly with `ONNX WASM ready` and zero console/page errors (`1.1s`) — **PASS** *(Note: external `fonts.googleapis.com` request is fulfilled with empty CSS in offline sandbox testing)*
  - **(b)** Clicking a sample tile (`sample_03.jpg`) classifies it and displays top-3 predictions (`1.1s`) — **PASS**
  - **(c)** Adjusting the confidence-floor slider to `0.95` switches the verdict to `Uncertain` (`1.2s`) — **PASS**
  - **(d)** Toggling "Where the model looked" runs the 49-patch occlusion batch and renders the 7×7 heatmap overlay (`2.4s`) — **PASS**
  - **(e)** Model page renders `Macro-F1 (Primary)` (`51.03%`), `Overall Accuracy` (`77.02%`), and the confusion matrix from `metrics.json` (`245ms`) — **PASS**
  - **(f)** Uploading a non-image file (`not-an-image.txt`, `text/plain`) displays a friendly `[role="alert"]` error state (`1.1s`) — **PASS**
