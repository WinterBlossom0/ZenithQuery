"use client";

import { useEffect, useRef } from "react";

/**
 * useReveal — attach to any element to get a scroll-triggered reveal animation.
 *
 * Uses IntersectionObserver. When the element enters the viewport, adds the
 * `.revealed` class, which globals.css hooks to fade + translate in.
 *
 * Usage:
 *   const ref = useReveal();
 *   <div ref={ref} data-reveal>...</div>
 *
 *   // With stagger delay (0-3):
 *   <div ref={ref} data-reveal data-reveal-delay="2">...</div>
 */
export default function useReveal({ threshold = 0.12, once = true } = {}) {
  const ref = useRef(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;

    // Respect reduced-motion: reveal immediately.
    if (window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) {
      el.classList.add("revealed");
      return;
    }

    const io = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("revealed");
            if (once) io.unobserve(entry.target);
          } else if (!once) {
            entry.target.classList.remove("revealed");
          }
        });
      },
      { threshold, rootMargin: "0px 0px -40px 0px" }
    );

    io.observe(el);
    return () => io.disconnect();
  }, [threshold, once]);

  return ref;
}
