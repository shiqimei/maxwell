// Maxwell Web UI — standalone Vite server (HMR in dev), decoupled from the C++ RaaS API.
// The C++ `maxwell` daemon only serves the REST API (/api/*, /metrics, /v1/*);
// this server serves the UI and proxies API calls to it.
//   MAXWELL_API   upstream API base (default http://127.0.0.1:5173 = `maxwell --http-port 5173`)
//   WEB_PORT      UI port (default 5174)
import { defineConfig } from 'vite';

const api = process.env.MAXWELL_API || 'http://127.0.0.1:5173';
const port = Number(process.env.WEB_PORT || 5174);
const proxy = {
  '/api': { target: api, changeOrigin: true },
  '/metrics': { target: api, changeOrigin: true },
};

export default defineConfig({
  server: { host: true, port, strictPort: true, proxy },
  preview: { host: true, port, strictPort: true, proxy },
});
