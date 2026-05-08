/** @type {import('tailwindcss').Config} */
module.exports = {
  content: ["./app/**/*.{js,jsx}", "./components/**/*.{js,jsx}", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      colors: {
        bg: "var(--color-bg)",
        surface: {
          DEFAULT: "var(--color-surface)",
          raised: "var(--color-surface-raised)",
        },
        border: {
          DEFAULT: "var(--color-border)",
          strong: "var(--color-border-strong)",
        },
        text: {
          DEFAULT: "var(--color-text)",
          secondary: "var(--color-text-secondary)",
          muted: "var(--color-text-muted)",
        },
        "text-secondary": "var(--color-text-secondary)",
        accent: {
          DEFAULT: "var(--color-accent)",
          hover: "var(--color-accent-hover)",
          soft: "var(--color-accent-soft)",
          ring: "var(--color-accent-ring)",
        },
        danger: "var(--color-danger)",
        warning: "var(--color-warning)",
        success: "var(--color-success)",
      },
      fontFamily: {
        sans: ["var(--font-inter)", "system-ui", "-apple-system", "sans-serif"],
        mono: ["var(--font-mono)", "ui-monospace", "monospace"],
      },
      fontSize: {
        micro: ["10px", { lineHeight: "1.4" }],
        metadata: ["11px", { lineHeight: "1.4" }],
        label: ["12px", { lineHeight: "1.4" }],
        secondary: ["13px", { lineHeight: "1.4" }],
        body: ["14px", { lineHeight: "1.65" }],
        lg: ["16px", { lineHeight: "1.6" }],
        xl: ["18px", { lineHeight: "1.4" }],
        "2xl": ["24px", { lineHeight: "1.3" }],
        "3xl": ["32px", { lineHeight: "1.2", letterSpacing: "-0.02em" }],
      },
      fontWeight: {
        normal: "400",
        medium: "500",
        semibold: "600",
        bold: "700",
      },
      animation: {
        "fade-in": "fadeIn 280ms cubic-bezier(0.2, 0.8, 0.2, 1) forwards",
        "pulse-loading": "pulseLoading 1.4s ease-in-out infinite",
        "shimmer": "shimmer 2s ease-in-out infinite",
      },
      transitionDuration: {
        150: "150ms",
        200: "200ms",
        250: "250ms",
        300: "300ms",
      },
      transitionTimingFunction: {
        "ease-out-soft": "cubic-bezier(0.2, 0.8, 0.2, 1)",
        "ease-in-out-soft": "cubic-bezier(0.4, 0, 0.2, 1)",
      },
      boxShadow: {
        glow: "0 0 0 1px var(--color-accent-ring), 0 0 24px -4px var(--color-accent-soft)",
        "glow-sm": "0 0 0 1px var(--color-accent-ring)",
      },
    },
  },
  plugins: [],
};
