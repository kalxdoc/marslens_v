export interface ClassDefinition {
  id: number;
  name: string;
  description: string;
}

export interface LabelsConfig {
  classes: ClassDefinition[];
  input_size: number;
  mean: [number, number, number];
  std: [number, number, number];
  mode: 'multiclass' | 'binary_crater';
}

export interface ClassMetric {
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface MetricsReport {
  accuracy: number;
  macro_f1: number;
  per_class: Record<string, ClassMetric>;
  confusion_matrix: number[][];
  n_test: number;
  dataset_version: string;
  doi: string;
  trained_on: string;
}

export interface SampleItem {
  id: string;
  filename: string;
  true_id: number;
  true_label: string;
  probs: number[];
}

export interface ModelStatus {
  state: 'idle' | 'loading' | 'ready' | 'error';
  progress: number;
  message: string;
  backend: 'wasm' | 'webgpu';
}

export interface PredictionItem {
  id: number;
  name: string;
  description: string;
  logit: number;
  probability: number;
}

export interface InferenceResult {
  predictions: PredictionItem[];
  logits: number[];
  probs: number[];
  elapsedMs: number;
}