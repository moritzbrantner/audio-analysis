import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  optimizeDeps: {
    exclude: ["@moritzbrantner/audio-generation-midi-wasm"],
  },
  plugins: [react()],
});
