import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Development: npm run dev serves on 5173 and forwards /api to the backend on port 8000
export default defineConfig({
  plugins: [react()],
  // Ant Design + ECharts bundle to over 2 MB; fine for an internal demo, so no code splitting
  build: { chunkSizeWarningLimit: 3000 },
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: "http://localhost:8000",
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api/, ""),
      },
    },
  },
});
