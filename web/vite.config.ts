import { fileURLToPath } from "node:url";
import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

const ortWasm = fileURLToPath(new URL("./node_modules/onnxruntime-web/dist/ort.wasm.min.mjs", import.meta.url));

export default defineConfig({
  base: "/mini-gpt/",
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: {
      "onnxruntime-web/dist/ort.wasm.min.mjs": ortWasm,
    },
  },
  optimizeDeps: {
    exclude: ["onnxruntime-web"],
  },
  server: {
    host: "127.0.0.1",
    port: 5173,
  },
  preview: {
    host: "127.0.0.1",
    port: 4173,
  },
  test: {
    environment: "node",
    include: ["src/**/*.test.ts"],
  },
});
