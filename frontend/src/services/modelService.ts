import type { InferenceResult, LabelsConfig, ModelStatus } from '../types/marslens';
import { buildOcclusionBatch } from './preprocess';

type OrtModule = typeof import('onnxruntime-web');

let ortLib: OrtModule | null = null;
let session: import('onnxruntime-web').InferenceSession | null = null;
let initPromise: Promise<ModelStatus> | null = null;

function softmax(logits: number[]): number[] {
  const maxLogit = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - maxLogit));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((v) => v / sum);
}

export async function initModel(
  _config?: LabelsConfig,
  onProgress?: (progress: number, message: string) => void
): Promise<ModelStatus> {
  if (session && ortLib) {
    return {
      state: 'ready',
      progress: 100,
      message: 'ONNX WASM ready',
      backend: 'wasm',
    };
  }

  if (initPromise) {
    return initPromise;
  }

  initPromise = (async (): Promise<ModelStatus> => {
    try {
      onProgress?.(20, 'Importing onnxruntime-web...');
      ortLib = await import('onnxruntime-web');
      if (ortLib.env?.wasm) {
        ortLib.env.wasm.numThreads = 1;
      }

      onProgress?.(55, 'Fetching marslens.onnx...');
      const headCheck = await fetch('/model/marslens.onnx', { method: 'HEAD' });
      if (!headCheck.ok) {
        throw new Error(`Failed to fetch /model/marslens.onnx (HTTP ${headCheck.status})`);
      }

      onProgress?.(80, 'Compiling WASM session...');
      session = await ortLib.InferenceSession.create('/model/marslens.onnx', {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });

      return {
        state: 'ready',
        progress: 100,
        message: 'ONNX WASM ready',
        backend: 'wasm',
      };
    } catch (err) {
      initPromise = null;
      const msg = err instanceof Error ? err.message : 'Failed to initialize ONNX Runtime session';
      return {
        state: 'error',
        progress: 100,
        message: msg,
        backend: 'wasm',
      };
    }
  })();

  return initPromise;
}

export async function runModel(
  tensorNCHW: Float32Array,
  config: LabelsConfig,
  batchSize = 1
): Promise<InferenceResult> {
  const start = performance.now();
  const size = config.input_size || 224;
  const numClasses = config.classes.length;

  if (!session || !ortLib) {
    const status = await initModel(config);
    if (status.state !== 'ready' || !session || !ortLib) {
      throw new Error(status.message || 'ONNX model session is not initialized.');
    }
  }

  const inputName = session.inputNames[0] ?? 'image';
  const inputTensor = new ortLib.Tensor('float32', tensorNCHW, [batchSize, 3, size, size]);
  const outputs = await session.run({ [inputName]: inputTensor });

  const outputMap = outputs as unknown as Record<string, { data: ArrayLike<number> } | undefined>;
  const logitsOut = outputMap.logits ?? outputMap[session.outputNames[0] ?? 'logits'];
  const probsOut = outputMap.probs ?? outputMap[session.outputNames[1] ?? 'probs'];

  const rawLogits = logitsOut ? Array.from(logitsOut.data) : [];
  const rawProbs = probsOut ? Array.from(probsOut.data) : softmax(rawLogits);

  const firstLogits = rawLogits.slice(0, numClasses);
  const firstProbs = rawProbs.slice(0, numClasses);

  const predictions = config.classes
    .map((cls, idx) => ({
      id: cls.id,
      name: cls.name,
      description: cls.description,
      logit: firstLogits[idx] ?? 0,
      probability: firstProbs[idx] ?? 0,
    }))
    .sort((a, b) => b.probability - a.probability);

  return {
    predictions,
    logits: rawLogits,
    probs: rawProbs,
    elapsedMs: performance.now() - start,
  };
}

export async function runOcclusionSensitivity(
  baseTensor: Float32Array,
  targetClassIndex: number,
  baselineProb: number,
  config: LabelsConfig
): Promise<{ heatmap: number[][]; elapsedMs: number }> {
  const start = performance.now();
  const size = config.input_size || 224;
  const { batch, gridDim } = buildOcclusionBatch(baseTensor, size, 56, 28);
  const totalPatches = gridDim * gridDim;
  const numClasses = config.classes.length;

  const batchResult = await runModel(batch, config, totalPatches);
  const drops: number[] = [];

  for (let i = 0; i < totalPatches; i++) {
    const occludedProb = batchResult.probs[i * numClasses + targetClassIndex] ?? 0;
    drops.push(Math.max(0, baselineProb - occludedProb));
  }

  const maxDrop = Math.max(...drops, 1e-6);
  const heatmap: number[][] = [];
  for (let r = 0; r < gridDim; r++) {
    const row: number[] = [];
    for (let c = 0; c < gridDim; c++) {
      row.push(drops[r * gridDim + c] / maxDrop);
    }
    heatmap.push(row);
  }

  return { heatmap, elapsedMs: performance.now() - start };
}