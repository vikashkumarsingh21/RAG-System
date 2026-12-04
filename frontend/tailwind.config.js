/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        paper: "#F7F5F0",
        card: "#FFFDF9",
        subtle: "#EFECE4",
        hairline: "#D6D1C7",
        ink: "#18181B",
        muted: "#52525B",
        accent: "#1E4D3B",
        "accent-hover": "#163B2D",
      },
      fontFamily: {
        serif: ['"Newsreader"', '"Georgia"', '"Times New Roman"', "serif"],
        sans: ['"Inter"', '"Segoe UI"', "system-ui", "sans-serif"],
        mono: ['"JetBrains Mono"', '"Consolas"', '"Courier New"', "monospace"],
      },
    },
  },
  plugins: [],
};
