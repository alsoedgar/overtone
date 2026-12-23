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
    // Keep image/frame allowlists aligned with kIndexCspHeader in
    // modules/web_ui/src/http_server.cpp without restricting Vite HMR.
    headers: {
      'Content-Security-Policy':
        "img-src 'self' data: blob: https://i.scdn.co https://mosaic.scdn.co " +
        "https://image-cdn-ak.spotifycdn.com https://image-cdn-fa.spotifycdn.com " +
        "https://lineup-images.scdn.co https://seeded-session-images.scdn.co " +
        "https://i.ytimg.com https://img.youtube.com https://i1.ytimg.com " +
        "https://i2.ytimg.com https://i3.ytimg.com https://i4.ytimg.com " +
        "https://i9.ytimg.com https://yt3.ggpht.com https://lh3.googleusercontent.com " +
        "https://i1.sndcdn.com https://i2.sndcdn.com https://i3.sndcdn.com " +
        "https://i4.sndcdn.com https://f4.bcbits.com https://i.vimeocdn.com; " +
        "frame-src https://open.spotify.com https://accounts.spotify.com",
    },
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
