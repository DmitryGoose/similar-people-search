import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api/v1/search': 'http://127.0.0.1:8765',
      '/portraits/': 'http://127.0.0.1:8765',
    },
  },
})
