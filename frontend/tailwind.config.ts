import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./src/**/*.{js,ts,jsx,tsx,mdx}"],
  theme: {
    extend: {
      colors: {
        hud: {
          bg: "#08080A",
          border: "#222222",
          muted: "#6B6B73",
          text: "#E8E8EC",
          tension: "#E85D4C",
          surprise: "#F0C14A",
          action: "#4CC9F0",
          mystery: "#A78BFA",
        },
      },
      fontFamily: {
        mono: [
          "var(--font-jetbrains)",
          "var(--font-geist-mono)",
          "ui-monospace",
          "SFMono-Regular",
          "Menlo",
          "monospace",
        ],
      },
      boxShadow: {
        reticle: "0 0 0 1px #222222",
      },
    },
  },
  plugins: [],
};

export default config;
