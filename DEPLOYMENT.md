# MarsLens — Vercel Deployment Guide

MarsLens is a static Vue 3 + Vite + TypeScript application that runs `marslens.onnx` directly in the browser via `onnxruntime-web` (WebAssembly). There is no backend server.

## Prerequisites

- Node.js 20+ and npm
- A [Vercel](https://vercel.com) account
- Vercel CLI (`npm install -g vercel`) or GitHub integration

## Vercel Configuration (`frontend/vercel.json`)

The `frontend/vercel.json` file configures:
- Static SPA routing (`/(.*) -> /index.html`)
- `Content-Type: application/octet-stream` and `Cache-Control: public, max-age=31536000, immutable` for `/model/(.*)\.onnx`
- `Content-Type: application/wasm` and `Cache-Control: public, max-age=31536000, immutable` for `/(.*)\.wasm`

## Option A: Deploy via Vercel CLI (from `frontend/`)

1. Verify the local production build and tests pass before deploying:
   ```powershell
   cd frontend
   npm ci
   npm test
   npm run build
   ```

2. Authenticate with Vercel (first time only):
   ```powershell
   npx vercel login
   ```

3. Deploy a preview build from `frontend/`:
   ```powershell
   npx vercel
   ```
   When prompted:
   - **Set up and deploy?** `Y`
   - **Link to existing project?** `N` (or `Y` if already created)
   - **In which directory is your code located?** `./` (since you are inside `frontend/`)
   - **Framework Preset:** `Vite`
   - **Build Command:** `npm run build`
   - **Output Directory:** `dist`

4. Deploy to production:
   ```powershell
   npx vercel --prod
   ```

## Option B: Deploy via Vercel Dashboard (GitHub Repo)

1. Push the repository to GitHub (ensuring `frontend/public/model/marslens.onnx`, `labels.json`, `metrics.json`, and `frontend/public/samples/*` are committed, and raw dataset files under `data/` are excluded by `.gitignore`).
2. In the Vercel Dashboard, click **Add New... -> Project** and import the repository.
3. Set **Root Directory** to `frontend`.
4. Confirm build settings:
   - **Framework Preset:** `Vite`
   - **Build Command:** `npm run build`
   - **Output Directory:** `dist`
5. Click **Deploy**.

## Post-Deploy Verification

Once deployed, open the production URL and verify:
1. The header status pill transitions to **ONNX WASM ready**.
2. Clicking any held-out test tile in **Classify** produces top-3 predictions.
3. Opening the **Model** tab renders the `metrics.json` confusion matrix (`n_test = 1,793`).
4. In browser DevTools Network tab, `/model/marslens.onnx` returns `Content-Type: application/octet-stream` and `.wasm` assets return `Content-Type: application/wasm`.
