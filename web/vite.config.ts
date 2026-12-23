import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';

const studioPort = process.env.OVERTONE_PORT || '8765';
if (!/^\d{1,5}$/.test(studioPort)) throw new Error('Invalid OVERTONE_PORT');
const studio = 'http://127.0.0.1:' + studioPort;

export default defineConfig(({ mode }) => ({
  resolve: {
    alias: {
      '#score': fileURLToPath(new URL(
        mode === 'compact' ? './src/compactScore.ts' : './src/score.ts',
        import.meta.url,
      )),
    },
  },
  base: '/',
  optimizeDeps: {
    include: mode === 'compact' ? [] : ['vexflow'],
  },
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: studio,
        configure(proxy) {
          // Only translate same-origin loopback requests. Keep the studio's
          // Host, Origin and X-Overtone-Request checks for other clients.
          proxy.on('proxyReq', (out, req) => {
            const { host, origin } = req.headers;
            if (!host || !/^(localhost|127\.0\.0\.1|\[::1\]):\d+$/.test(host)) return;
            if (origin && origin !== 'http://' + host) return;
            out.setHeader('host', new URL(studio).host);
            if (origin) out.setHeader('origin', studio);
          });
        },
      },
    },
  },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
    target: 'es2022',
  },
}));
