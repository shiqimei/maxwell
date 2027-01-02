// Maxwell Web UI — standalone Vite server (React Fast Refresh / HMR), decoupled from the C++ RaaS API.
// The C++ `maxwell` daemon only serves the REST API (/api/*, /metrics, /v1/*); this server proxies to it.
//   MAXWELL_API   upstream API base (default http://127.0.0.1:5173 = `maxwell --http-port 5173`)
//   WEB_PORT      UI port (default 5174)
import path from "node:path";

import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const api = process.env.MAXWELL_API || "http://127.0.0.1:5173";
const port = Number(process.env.WEB_PORT || 5174);
const proxy = {
  "/api": { target: api, changeOrigin: true },
  "/metrics": { target: api, changeOrigin: true },
};

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: { alias: { "@": path.resolve(__dirname, "./src") } },
  // *.ts.net: HTTPS via `tailscale serve` (see README); Vite rejects unknown Host headers otherwise.
  server: { host: true, port, strictPort: true, proxy, allowedHosts: [".ts.net"] },
  preview: { host: true, port, strictPort: true, proxy, allowedHosts: [".ts.net"] },
  build: {
    outDir: "dist",
    sourcemap: false,
    rollupOptions: {
      output: {
        // Stable vendor chunks: app edits don't invalidate cached React/Radix/recharts bundles.
        manualChunks(id) {
          if (!id.includes("node_modules")) return;
          if (/recharts|d3-|victory/.test(id)) return "charts";
          if (/highlight\.js/.test(id)) return "highlight";
          if (/katex|react-markdown|remark-|rehype-|micromark|mdast-|hast-|unified|unist-|vfile/.test(id)) return "markdown";
          if (/@radix-ui|lucide-react|sonner/.test(id)) return "ui";
          if (/react-dom|react-router|scheduler|@tanstack/.test(id)) return "react";
        },
      },
    },
  },
});
