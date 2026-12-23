import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  optimizeDeps: {
    exclude: ["@moritzbrantner/audio-analysis-transcription-wasm"],
  },
  plugins: [react()],
});
