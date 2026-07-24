import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The API host/port comes from the environment so the demo can point the UI at
// any backend without code changes.
const apiTarget = process.env.VITE_API_TARGET ?? "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    port: Number(process.env.WEB_PORT ?? 5173),
    proxy: {
      "/api": { target: apiTarget, changeOrigin: true },
    },
  },
});
