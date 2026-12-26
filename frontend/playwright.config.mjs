import { defineConfig } from '@playwright/test'

export default defineConfig({
  testDir: './e2e',

  timeout: 120000,

  expect: {
    timeout: 20000,
  },

  fullyParallel: false,

  workers: 1,

  retries: 0,

  reporter: [
    ['list'],
    ['html', {
      open: 'never',
      outputFolder: 'playwright-report',
    }],
  ],

  outputDir: 'test-results',

  use: {
    baseURL: 'http://127.0.0.1:5173',
    browserName: 'chromium',

    viewport: {
      width: 1440,
      height: 900,
    },

    screenshot: 'only-on-failure',
    trace: 'retain-on-failure',

    reducedMotion: 'reduce',
  },
})
