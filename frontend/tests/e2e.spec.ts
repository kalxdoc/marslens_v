import { test, expect } from '@playwright/test';

test.describe('MarsLens E2E Suite', () => {
  test('(a) home page loads cleanly with ONNX WASM ready and no console/page errors', async ({ page }) => {
    await page.route('https://fonts.googleapis.com/**', (route) =>
      route.fulfill({ status: 200, contentType: 'text/css', body: '' })
    );
    const errors: string[] = [];
    page.on('pageerror', (err) => errors.push(`pageerror: ${err.message}`));
    page.on('console', (msg) => {
      if (msg.type() === 'error') {
        errors.push(`console.error: ${msg.text()}`);
      }
    });

    await page.goto('/');
    await expect(page).toHaveTitle(/MarsLens/);
    await expect(page.getByRole('heading', { name: 'MarsLens' })).toBeVisible();
    await expect(page.getByText('ONNX WASM ready')).toBeVisible({ timeout: 30_000 });
    await expect(page.getByText('Held-Out Test Tiles (24)')).toBeVisible();

    expect(errors).toEqual([]);
  });

  test('(b) clicking a sample tile classifies it and displays top-3 predictions', async ({ page }) => {
    await page.goto('/');
    await expect(page.getByText('ONNX WASM ready')).toBeVisible({ timeout: 30_000 });

    // Click sample_03.jpg (crater)
    const sampleButtons = page.locator('section').filter({ hasText: 'Held-Out Test Tiles' }).locator('button');
    await sampleButtons.nth(3).click();

    const readout = page.locator('section').filter({ hasText: '03 / Survey Readout' });
    await expect(readout).toContainText('sample_03.jpg', { timeout: 15_000 });
    await expect(readout.getByRole('heading', { level: 3 })).toContainText(/crater/i);

    // Top-3 bars container has 3 prediction items
    const top3Bars = readout.locator('.mt-4.space-y-2\\.5 > div');
    await expect(top3Bars).toHaveCount(3);
  });

  test('(c) adjusting the confidence-floor slider switches the verdict to Uncertain', async ({ page }) => {
    await page.goto('/');
    await expect(page.getByText('ONNX WASM ready')).toBeVisible({ timeout: 30_000 });

    // Select sample_00.jpg (top prob ~0.83)
    const sampleButtons = page.locator('section').filter({ hasText: 'Held-Out Test Tiles' }).locator('button');
    await sampleButtons.nth(0).click();

    const readout = page.locator('section').filter({ hasText: '03 / Survey Readout' });
    await expect(readout).toContainText('sample_00.jpg', { timeout: 15_000 });
    await expect(readout.getByRole('heading', { level: 3 })).not.toHaveText('Uncertain');

    // Raise confidence floor slider to 0.95 (95%)
    const slider = page.locator('#conf-floor');
    await slider.fill('0.95');
    await slider.dispatchEvent('input');

    await expect(readout.getByRole('heading', { level: 3 })).toHaveText('Uncertain');
    await expect(readout).toContainText('below your 95% confidence floor');
  });

  test('(d) toggling "Where the model looked" renders the occlusion heatmap overlay', async ({ page }) => {
    await page.goto('/');
    await expect(page.getByText('ONNX WASM ready')).toBeVisible({ timeout: 30_000 });

    const readout = page.locator('section').filter({ hasText: '03 / Survey Readout' });
    await expect(readout).toContainText('sample_00.jpg', { timeout: 15_000 });

    const toggle = page.getByLabel('Where the model looked');
    await toggle.check();

    // Wait for 49-patch occlusion grid (7x7 = 49 cells) to render
    const heatmapGrid = readout.locator('.grid-cols-7.grid-rows-7');
    await expect(heatmapGrid).toBeVisible({ timeout: 30_000 });
    await expect(heatmapGrid.locator('> div')).toHaveCount(49);
  });

  test('(e) Model page renders the confusion matrix from metrics.json', async ({ page }) => {
    await page.goto('/');
    await page.getByRole('button', { name: 'Model' }).click();

    await expect(page.getByText('Macro-F1 (Primary)')).toBeVisible();
    await expect(page.getByText('51.03%')).toBeVisible();
    await expect(page.getByText('77.02%')).toBeVisible();
    await expect(page.getByText(/Confusion Matrix/i)).toBeVisible();
    // Verify exact cell value from metrics.json (other->other = 1158)
    await expect(page.getByRole('cell', { name: '1158' })).toBeVisible();
  });

  test('(f) uploading a non-image file displays a friendly error state', async ({ page }) => {
    await page.goto('/');
    await expect(page.getByText('ONNX WASM ready')).toBeVisible({ timeout: 30_000 });

    const fileInput = page.locator('input[type="file"]');
    await fileInput.setInputFiles({
      name: 'not-an-image.txt',
      mimeType: 'text/plain',
      buffer: Buffer.from('hello mars'),
    });

    const alert = page.getByRole('alert');
    await expect(alert).toBeVisible();
    await expect(alert).toContainText('Unsupported file type "text/plain"');
  });
});
