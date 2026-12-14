import type { LabelsConfig } from '../types/marslens';

export function imageDataToNCHW(
  rgba: Uint8ClampedArray,
  size: number,
  mean: [number, number, number] = [0.5, 0.5, 0.5],
  std: [number, number, number] = [0.5, 0.5, 0.5]
): Float32Array {
  const area = size * size;
  const tensor = new Float32Array(3 * area);

  for (let i = 0; i < area; i++) {
    const offset = i * 4;
    const r = rgba[offset];
    const g = rgba[offset + 1];
    const b = rgba[offset + 2];
    const gray = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0;

    tensor[i] = (gray - mean[0]) / std[0];
    tensor[area + i] = (gray - mean[1]) / std[1];
    tensor[2 * area + i] = (gray - mean[2]) / std[2];
  }

  return tensor;
}

export async function fileOrUrlToTensor(
  source: File | string,
  config: LabelsConfig
): Promise<{ tensor: Float32Array; previewUrl: string }> {
  const size = config.input_size || 224;
  const previewUrl = typeof source === 'string' ? source : URL.createObjectURL(source);

  const img = await new Promise<HTMLImageElement>((resolve, reject) => {
    const el = new Image();
    el.crossOrigin = 'anonymous';
    el.onload = () => resolve(el);
    el.onerror = () => reject(new Error('Failed to decode image file.'));
    el.src = previewUrl;
  });

  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('2D canvas context unavailable.');
  }
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(img, 0, 0, size, size);

  const imgData = ctx.getImageData(0, 0, size, size);
  const tensor = imageDataToNCHW(imgData.data, size, config.mean, config.std);
  return { tensor, previewUrl };
}

export function buildOcclusionBatch(
  baseTensor: Float32Array,
  size = 224,
  patchSize = 56,
  stride = 28
): { batch: Float32Array; gridDim: number } {
  const gridDim = Math.floor((size - patchSize) / stride) + 1;
  const totalPatches = gridDim * gridDim;
  const singleLen = 3 * size * size;
  const area = size * size;
  const batch = new Float32Array(totalPatches * singleLen);

  let idx = 0;
  for (let gy = 0; gy < gridDim; gy++) {
    const y0 = gy * stride;
    for (let gx = 0; gx < gridDim; gx++) {
      const x0 = gx * stride;
      const dstOffset = idx * singleLen;
      batch.set(baseTensor, dstOffset);

      for (let y = y0; y < y0 + patchSize; y++) {
        for (let x = x0; x < x0 + patchSize; x++) {
          const px = y * size + x;
          batch[dstOffset + px] = 0.0;
          batch[dstOffset + area + px] = 0.0;
          batch[dstOffset + 2 * area + px] = 0.0;
        }
      }
      idx++;
    }
  }

  return { batch, gridDim };
}