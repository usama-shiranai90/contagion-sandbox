import { fileURLToPath, URL } from 'node:url';
import { defineConfig } from 'vite';
import preact from '@preact/preset-vite';

export default defineConfig({
  // Relative asset URLs so the bundle is deployable to a project subpath
  // (e.g. GitHub Pages at /contagion-sandbox/) without a rebuild.
  base: './',
  plugins: [preact()],
  resolve: {
    alias: {
      '@wasm': fileURLToPath(new URL('./crates/contagion-wasm/pkg', import.meta.url)),
    },
  },
  build: {
    target: 'es2022',
    outDir: 'dist',
    emptyOutDir: true,
  },
  server: {
    // Honour PORT so the dev server can be placed on a free port by tooling.
    port: process.env.PORT ? Number(process.env.PORT) : 5173,
  },
});
