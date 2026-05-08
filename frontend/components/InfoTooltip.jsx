"use client";

import { Info, X } from "lucide-react";
import { useState, useRef, useEffect } from "react";

/**
 * ⓘ Info tooltip — click to reveal a description of what a UI element means.
 * Renders as a small circled "i" icon. On click, shows a floating tooltip panel.
 */
export default function InfoTooltip({ text, className = "" }) {
  const [open, setOpen] = useState(false);
  const ref = useRef(null);

  useEffect(() => {
    if (!open) return;
    function handleClickOutside(e) {
      if (ref.current && !ref.current.contains(e.target)) {
        setOpen(false);
      }
    }
    document.addEventListener("mousedown", handleClickOutside);
    return () => document.removeEventListener("mousedown", handleClickOutside);
  }, [open]);

  return (
    <span ref={ref} className={`relative inline-flex ${className}`}>
      <button
        onClick={(e) => {
          e.stopPropagation();
          setOpen((v) => !v);
        }}
        className="inline-flex items-center justify-center w-4 h-4 rounded-full border border-text-muted/40 text-text-muted hover:border-accent hover:text-accent transition-colors duration-150"
        aria-label="More info"
      >
        <Info size={10} />
      </button>
      {open && (
        <div className="absolute z-50 bottom-full left-1/2 -translate-x-1/2 mb-2 w-64 rounded-xl glass-strong p-3 text-secondary text-text-secondary leading-relaxed animate-fade-in shadow-lg">
          <button
            onClick={() => setOpen(false)}
            className="absolute top-2 right-2 text-text-muted hover:text-text transition-colors"
            aria-label="Close"
          >
            <X size={12} />
          </button>
          <p className="pr-4">{text}</p>
        </div>
      )}
    </span>
  );
}
