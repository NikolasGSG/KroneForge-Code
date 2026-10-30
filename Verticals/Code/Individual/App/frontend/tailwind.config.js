/** @type {import('tailwindcss').Config} */
export default {
  content: [
    './src/**/*.{html,js,svelte,ts}',
    '../../../../../SharedCore/UI/**/*.{html,js,svelte,ts}'
  ],
  theme: {
    extend: {
      colors: {
        'dark-black': '#09090b',
        'dark-blue': '#0f172a',
        'dark-gray': '#1e293b',
        'accent-blue': '#3b82f6',
        'text-main': '#f8fafc',
        'text-muted': '#94a3b8',
        'chat-bg': '#0a1128',
      },
      fontFamily: {
        sans: ['"Red Hat Mono"', 'monospace'],
        mono: ['"Red Hat Mono"', 'monospace'],
      },
      animation: {
        'gradient-xy': 'gradient-xy 15s ease infinite',
        'gradient-radial': 'gradient-radial 10s ease infinite',
      },
      keyframes: {
        'gradient-xy': {
          '0%, 100%': { 'background-size': '400% 400%', 'background-position': 'left center' },
          '50%': { 'background-size': '200% 200%', 'background-position': 'right center' }
        },
        'gradient-radial': {
          '0%, 100%': { 'background-size': '200% 200%', 'background-position': 'center' },
          '50%': { 'background-size': '120% 120%', 'background-position': 'top right' }
        }
      }
    },
  },
  plugins: [],
}
