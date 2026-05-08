"use client";
import { ArrowUp } from "lucide-react";
import { useState, useRef, useEffect } from "react";

export default function QueryInput({ disabled, onSubmit }) {
  const [value, setValue] = useState("");
  const [focused, setFocused] = useState(false);
  const textareaRef = useRef(null);

  function send(e) {
    e.preventDefault();
    const q = value.trim();
    if (!q || disabled) return;
    onSubmit(q);
    setValue("");
    if (textareaRef.current) {
      textareaRef.current.style.height = "52px";
    }
  }

  const canSend = value.trim().length > 0 && !disabled;

  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = "52px";
      textareaRef.current.style.height =
        Math.min(textareaRef.current.scrollHeight, 200) + "px";
    }
  }, [value]);

  return (
    <div className="pointer-events-none fixed bottom-0 left-0 right-0 md:left-[260px] z-30">
      {/* Fade gradient behind input so content scrolls out cleanly */}
      <div
        className="h-24 -mt-24 bg-gradient-to-t from-bg via-bg/80 to-transparent pointer-events-none"
        aria-hidden="true"
      />
      <div className="pointer-events-auto px-4 pb-5">
        <form onSubmit={send} className="mx-auto max-w-3xl">
          <div
            className={`group relative flex items-end rounded-[22px] glass-strong transition-all duration-200 ease-out-soft ${
              focused ? "shadow-glow" : "shadow-[0_12px_32px_-12px_rgba(0,0,0,0.6)]"
            }`}
          >
            <textarea
              ref={textareaRef}
              value={value}
              onChange={(e) => setValue(e.target.value)}
              onFocus={() => setFocused(true)}
              onBlur={() => setFocused(false)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  send(e);
                }
              }}
              rows={1}
              placeholder="Describe symptoms or ask a clinical question..."
              disabled={disabled}
              className="min-h-[52px] max-h-[200px] flex-1 resize-none bg-transparent py-4 pl-5 pr-2 text-body text-text placeholder:text-text-muted focus:outline-none disabled:opacity-50"
              style={{ height: "52px" }}
            />
            <button
              type="submit"
              disabled={!canSend}
              className={`mb-3 mr-3 flex h-9 w-9 items-center justify-center rounded-full transition-all duration-200 ease-out-soft ${
                canSend
                  ? "bg-accent text-bg opacity-100 hover:bg-accent-hover hover:scale-105 shadow-glow-sm"
                  : "bg-border text-text-muted opacity-60 pointer-events-none"
              }`}
              aria-label="Send message"
            >
              <ArrowUp size={18} strokeWidth={2.5} />
            </button>
          </div>
          <div className="mt-2 h-2" aria-hidden="true" />
        </form>
      </div>
    </div>
  );
}
