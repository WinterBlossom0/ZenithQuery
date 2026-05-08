import { Inter, JetBrains_Mono } from "next/font/google";
import "./globals.css";

const inter = Inter({
  subsets: ["latin"],
  weight: ["400", "500", "600", "700"],
  variable: "--font-inter",
});

const mono = JetBrains_Mono({
  subsets: ["latin"],
  weight: ["400", "500"],
  variable: "--font-mono",
});

export const metadata = {
  title: "ZenithQuery — Medical Diagnostic Engine",
  description: "Local medical diagnostic RAG with TurboQuant compression, dual-hypothesis reasoning, and provenance-first responses.",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body className={`${inter.variable} ${mono.variable} bg-bg text-text antialiased`}>
        {children}
      </body>
    </html>
  );
}
