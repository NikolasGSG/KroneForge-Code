import { mount } from 'svelte'
import './app.css'
import App from './App.svelte'
import { showToast } from './lib/store'

// Global unhandled error interception for WebView resilience
if (typeof window !== 'undefined') {
  window.addEventListener('error', (event) => {
    console.error('KroneForge Global Window Error:', event.error || event.message);
    if (event.message && !event.message.includes('ResizeObserver')) {
      showToast(event.message, 'error', 'Runtime Error', 6000);
    }
  });

  window.addEventListener('unhandledrejection', (event) => {
    console.error('KroneForge Unhandled Promise Rejection:', event.reason);
    const msg = typeof event.reason === 'string' ? event.reason : event.reason?.message;
    if (msg) {
      showToast(msg, 'warning', 'Async Operation Alert', 5000);
    }
  });
}

const target = document.getElementById('app');
if (!target) {
  throw new Error('Fatal: #app root element not found in DOM.');
}

const app = mount(App, {
  target,
});

export default app;
