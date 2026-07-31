import { defineConfig, devices } from '@playwright/test';

/**
 * One smoke test, run against the production bundle.
 *
 * Against `dist` rather than the dev server on purpose: the things most likely
 * to break in this project's build are wasm asset resolution and the relative
 * `base` path, and neither is exercised by Vite's dev middleware.
 */
export default defineConfig({
  testDir: './e2e',
  fullyParallel: true,
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 1 : 0,
  workers: 1,
  reporter: process.env.CI ? 'github' : 'list',
  timeout: 60_000,

  use: {
    baseURL: 'http://127.0.0.1:4173',
    trace: 'on-first-retry',
  },

  projects: [
    {
      name: 'chromium',
      use: {
        ...devices['Desktop Chrome'],
        // The renderer needs real WebGL2, which headless Chromium only provides
        // through SwiftShader unless it is asked for explicitly.
        launchOptions: {
          args: ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
        },
      },
    },
  ],

  webServer: {
    // Bound explicitly to 127.0.0.1: Vite's default `localhost` resolves to ::1
    // on Windows, and Playwright's readiness probe then never connects.
    command: 'npx vite preview --port 4173 --strictPort --host 127.0.0.1',
    url: 'http://127.0.0.1:4173',
    reuseExistingServer: !process.env.CI,
    timeout: 120_000,
  },
});
