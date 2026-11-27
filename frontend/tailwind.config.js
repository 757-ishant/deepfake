/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  darkMode: 'class',
  theme: {
    extend: {
      colors: {
        surface: {
          950: '#0b0e14',
          900: '#121722',
          850: '#161c28',
          800: '#1d2535',
          700: '#273349',
          border: 'rgba(255, 255, 255, 0.08)',
          'border-subtle': 'rgba(255, 255, 255, 0.05)',
        },
        slate: {
          150: '#e8edf5',
          250: '#c5d0e0',
          350: '#9aa6b8',
        },
        // Refined calm verdict colors (strictly no neon)
        sage: {
          900: '#14291a',
          800: '#1d3d27',
          700: '#2b5837',
          600: '#3a7249',
          500: '#4e8d5f',
          400: '#69a87a',
          300: '#8dc49d',
          border: 'rgba(78, 141, 95, 0.35)',
        },
        rust: {
          900: '#2b1416',
          800: '#421d20',
          700: '#612a2e',
          600: '#85393f',
          500: '#a6474e',
          400: '#c0636a',
          300: '#d98b90',
          border: 'rgba(166, 71, 78, 0.35)',
        },
        sand: {
          900: '#281f13',
          800: '#3d301e',
          700: '#58462b',
          600: '#7a623d',
          500: '#9e7f4f',
          400: '#bca06f',
          300: '#d6be95',
          border: 'rgba(158, 127, 79, 0.35)',
        },
      },
    },
  },
  plugins: [],
}
