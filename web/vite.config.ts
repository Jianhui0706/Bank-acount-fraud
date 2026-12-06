import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// 本机开发：npm run dev，前端在 5173，/api 开头的请求转给本机 8000 端口的后端
export default defineConfig({
  plugins: [react()],
  // Ant Design + ECharts 打包后两兆多，内部演示用，不拆包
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
