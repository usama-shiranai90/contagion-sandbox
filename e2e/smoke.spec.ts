import { expect, test } from '@playwright/test';

/**
 * The one UI smoke test called for in the brief.
 *
 * Deliberately narrow. The model's correctness is established by the Rust
 * validation suite, which can run thousands of epidemics in the time a browser
 * takes to start. What only a browser can tell us is whether the pieces are
 * wired together: does the wasm module instantiate, does WebGL actually put
 * coloured pixels on the canvas, does the loop advance, and does a shared link
 * restore its scenario. That is what this covers.
 */

/** Waits for the network build to finish and the first frame to land. */
async function waitForReady(page: import('@playwright/test').Page) {
  await expect(page.getByRole('heading', { name: 'Contagion Sandbox' })).toBeVisible();
  await expect(page.locator('.agent-field__overlay')).toHaveCount(0, { timeout: 45_000 });
  await expect(page.locator('canvas').first()).toBeVisible();
}

test('loads, renders the agent field, and advances the simulation', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(String(error)));
  page.on('console', (message) => {
    if (message.type() === 'error') errors.push(message.text());
  });

  await page.goto('/');
  await waitForReady(page);

  // The wasm core reached the page: the network summary is populated from it.
  await expect(page.getByText('R₀ (all layers)')).toBeVisible();

  // A WebGL2 context exists at all.
  const hasContext = await page.evaluate(() => {
    const canvas = document.querySelector('canvas') as HTMLCanvasElement;
    return canvas.getContext('webgl2') !== null;
  });
  expect(hasContext, 'no WebGL2 context on the agent field').toBe(true);

  // That the field is *live* is checked by comparing composited frames rather
  // than by reading the framebuffer back. `preserveDrawingBuffer` is off — the
  // buffer is cleared once composited, so a direct `readPixels` after the fact
  // returns a blank image even when rendering is working perfectly. Comparing
  // two screenshots also tests more: not just that something was drawn, but
  // that agent state actually reaches the GPU as the epidemic spreads.
  const field = page.locator('.agent-field__canvas');
  const before = await field.screenshot();

  await page.getByRole('button', { name: 'Play' }).click();
  await expect(page.getByRole('button', { name: 'Pause' })).toBeVisible();
  await page.waitForTimeout(3_000);
  await page.getByRole('button', { name: 'Pause' }).click();

  const after = await field.screenshot();
  expect(before.byteLength, 'canvas screenshot was empty').toBeGreaterThan(1_000);
  expect(
    Buffer.compare(before, after),
    'the agent field did not change as the epidemic ran',
  ).not.toBe(0);

  // The clock advanced, and the epidemic actually infected somebody.
  await expect(page.locator('.masthead__readout').first()).not.toContainText('Day0.0');
  const everInfected = await page.locator('.masthead__readout').last().innerText();
  expect(everInfected).not.toContain('0.0%');

  expect(errors, `console/page errors: ${errors.join(' | ')}`).toHaveLength(0);
});

test('a shared link restores its scenario', async ({ page }) => {
  // Barabási–Albert, household and workplace layers off, vaccination on.
  const hash = '#v1&topo=2&hh=0&wp=0&b=0.055&i0=200&vax=1&vaxc=0.2&vaxe=0.95';
  await page.goto(`/${hash}`);
  await waitForReady(page);

  await expect(page.getByLabel('Community topology')).toHaveValue('2');

  await page.getByRole('tab', { name: 'Interventions' }).click();
  await expect(page.getByRole('heading', { name: 'Vaccination' })).toBeVisible();

  // The address bar keeps carrying the scenario.
  expect(decodeURIComponent(page.url())).toContain('topo=2');
  expect(decodeURIComponent(page.url())).toContain('vax=1');
});

test('the outbreak is reachable without sight', async ({ page }) => {
  await page.goto('/');
  await waitForReady(page);

  // The canvas is the whole visual story and must not be an unlabelled blank.
  await expect(page.locator('.agent-field__canvas')).toHaveAttribute(
    'aria-label',
    /infectious/,
  );

  await page.getByRole('tab', { name: 'Listen' }).click();

  // A polite live region carrying the same information as the chart.
  const summary = page.locator('.live-summary');
  await expect(summary).toHaveAttribute('aria-live', 'polite');
  await expect(summary).toContainText('Day');
  await expect(summary).toContainText('infectious');

  // Keyboard control, asserted through the live region rather than through the
  // transport buttons: those live in the Model panel, which is unmounted while
  // this tab is open. Checking the region is the stronger test anyway — it
  // proves the whole non-visual path works end to end, from keypress through
  // the simulation to something a screen reader would announce.
  // Focus is still on the tab button that was just clicked, and the shortcut
  // handler deliberately ignores keys aimed at a focused control — Space on a
  // button must re-activate that button, not silently do something else. Blur
  // first, exactly as a user tabbing away would.
  await page.evaluate(() => (document.activeElement as HTMLElement | null)?.blur());

  await expect(summary).toContainText('Day 0.');
  await page.keyboard.press('Space');
  await expect(summary).not.toContainText('Day 0.', { timeout: 15_000 });

  await page.keyboard.press('Space');
  const paused = await summary.textContent();
  await page.waitForTimeout(600);
  expect(await summary.textContent(), 'Space should have paused the run').toBe(paused);
});

test('the responsible-use disclaimer is present and not dismissible', async ({ page }) => {
  await page.goto('/');
  const disclaimer = page.locator('.disclaimer');
  await expect(disclaimer).toBeVisible();
  await expect(disclaimer).toContainText('not a forecast');
  // No control anywhere in it that could remove it.
  await expect(disclaimer.locator('button')).toHaveCount(0);
});
