import { describe, expect, it } from 'vitest';
import { buildOcclusionBatch, imageDataToNCHW } from './preprocess';

describe('preprocess', () => {
  it('converts RGBA image data to grayscale NCHW normalized to [-1, 1]', () => {
    const size = 2;
    // Pixel 0: black (0,0,0), Pixel 1: white (255,255,255), Pixel 2: mid-gray (128,128,128), Pixel 3: pure red (255,0,0)
    const rgba = new Uint8ClampedArray([
      0, 0, 0, 255,
      255, 255, 255, 255,
      128, 128, 128, 255,
      255, 0, 0, 255,
    ]);

    const tensor = imageDataToNCHW(rgba, size, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]);
    expect(tensor.length).toBe(3 * size * size);

    // Channel 0, 1, 2 should be identical for grayscale
    for (let i = 0; i < 4; i++) {
      expect(tensor[i]).toBeCloseTo(tensor[4 + i], 6);
      expect(tensor[i]).toBeCloseTo(tensor[8 + i], 6);
    }

    // Black -> -1.0, White -> +1.0, Red -> (0.299 - 0.5) / 0.5 = -0.402
    expect(tensor[0]).toBeCloseTo(-1.0, 5);
    expect(tensor[1]).toBeCloseTo(1.0, 5);
    expect(tensor[3]).toBeCloseTo(-0.402, 3);
  });

  it('builds a 49-patch (7x7) occlusion batch with zeroed 56x56 patches', () => {
    const size = 224;
    const base = new Float32Array(3 * size * size).fill(0.75);
    const { batch, gridDim } = buildOcclusionBatch(base, size, 56, 28);

    expect(gridDim).toBe(7);
    expect(batch.length).toBe(49 * 3 * size * size);

    // Patch 0 covers [0..56, 0..56]: top-left pixel (0,0) must be 0.0 across all 3 channels
    expect(batch[0]).toBe(0.0);
    expect(batch[size * size]).toBe(0.0);
    expect(batch[2 * size * size]).toBe(0.0);

    // Pixel (60, 60) is outside patch 0, so it remains 0.75
    const outsideIdx = 60 * size + 60;
    expect(batch[outsideIdx]).toBeCloseTo(0.75, 6);
  });
});
