import { test, expect } from '@playwright/test';
import fs from 'node:fs';
import path from 'node:path';

interface SampleRecord {
  id: string;
  filename: string;
  true_label: string;
  true_id: number;
  probs: number[];
}

interface LabelsRecord {
  classes: { id: number; name: string }[];
}

test('Browser ONNX probabilities match PyTorch probabilities (< 1e-3) for all 24 samples', async ({ page }) => {
  const samplesPath = path.resolve(process.cwd(), 'public/samples/samples.json');
  const labelsPath = path.resolve(process.cwd(), 'public/model/labels.json');
  const ptSampleProbsPath = path.resolve(
    'C:/Users/shafi/.gemini/antigravity/brain/a0c7bcca-1570-46e5-8409-85611ba151ef/scratch/pytorch_sample_probs.json'
  );

  const samplesJson = JSON.parse(fs.readFileSync(samplesPath, 'utf-8')) as { samples: SampleRecord[] };
  const labelsJson = JSON.parse(fs.readFileSync(labelsPath, 'utf-8')) as LabelsRecord;
  const ptSampleProbs = JSON.parse(fs.readFileSync(ptSampleProbsPath, 'utf-8')) as Record<string, number[]>;
  const samples = samplesJson.samples;
  const classNames = labelsJson.classes.map((c) => c.name);

  await page.goto('/');
  await expect(page.getByText('ONNX WASM ready')).toBeVisible({ timeout: 30_000 });

  // Open the "How the number was made" drawer once so all 8 class probabilities are rendered
  const drawerButton = page.getByRole('button', { name: /How the number was made/i });
  await expect(drawerButton).toBeVisible();
  await drawerButton.click();

  const rows: string[] = [];
  let globalMaxDiff = 0;

  for (let i = 0; i < samples.length; i++) {
    const sample = samples[i];
    const ptProbs = ptSampleProbs[sample.filename];
    expect(ptProbs, `Missing PyTorch probs for ${sample.filename}`).toBeDefined();

    const tile = page.locator('section').filter({ hasText: 'Held-Out Test Tiles' }).locator('button').nth(i);
    await tile.click();

    const readout = page.locator('section').filter({ hasText: '03 / Survey Readout' });
    await expect(readout).toContainText(sample.filename, {
      timeout: 15_000,
    });
    await expect(readout).toHaveAttribute('aria-busy', 'false', { timeout: 15_000 });

    const tableRows = page.locator('section').filter({ hasText: '03 / Survey Readout' }).locator('tbody tr');
    await expect(tableRows).toHaveCount(classNames.length);

    const browserProbs = new Array<number>(classNames.length).fill(0);
    for (let r = 0; r < classNames.length; r++) {
      const cells = tableRows.nth(r).locator('td');
      const clsName = (await cells.nth(0).innerText()).trim().toLowerCase();
      const probText = (await cells.nth(2).innerText()).trim().replace('%', '');
      const clsIdx = classNames.indexOf(clsName);
      expect(clsIdx, `Unknown class name "${clsName}"`).toBeGreaterThanOrEqual(0);
      browserProbs[clsIdx] = parseFloat(probText) / 100.0;
    }

    let sampleMaxDiff = 0;
    for (let c = 0; c < classNames.length; c++) {
      const diff = Math.abs(browserProbs[c] - ptProbs[c]);
      if (diff > sampleMaxDiff) sampleMaxDiff = diff;
    }
    if (sampleMaxDiff > globalMaxDiff) globalMaxDiff = sampleMaxDiff;

    const ptTopIdx = ptProbs.indexOf(Math.max(...ptProbs));
    const onnxTopIdx = browserProbs.indexOf(Math.max(...browserProbs));

    rows.push(
      `| ${sample.filename.padEnd(13)} | ${sample.true_label.padEnd(13)} | ${classNames[ptTopIdx].padEnd(13)} (${ptProbs[ptTopIdx].toFixed(4)}) | ${classNames[onnxTopIdx].padEnd(13)} (${browserProbs[onnxTopIdx].toFixed(4)}) | ${sampleMaxDiff.toExponential(2)} |`
    );

    expect(
      sampleMaxDiff,
      `Parity failed for ${sample.filename}: max abs diff ${sampleMaxDiff} >= 1e-3`
    ).toBeLessThan(1e-3);
  }

  console.log('\n=== Browser ONNX vs PyTorch Parity Table (All 24 Samples) ===');
  console.log('| Sample        | True Label    | PyTorch Top (Prob)     | Browser ONNX Top (Prob)| Max |Diff|  |');
  console.log('|---------------|---------------|------------------------|------------------------|-------------|');
  for (const row of rows) {
    console.log(row);
  }
  console.log(`Global max absolute difference across all ${samples.length} samples: ${globalMaxDiff.toExponential(3)} (< 1e-3 PASS)`);
});
