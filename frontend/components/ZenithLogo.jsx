/**
 * ZenithLogo — inline SVG mark + wordmark for ZenithQuery.
 *
 * Design: a rotated-square ("diamond") precision mark cut horizontally by a
 * single ECG-pulse waveform. The diamond reads as clinical precision / target;
 * the pulse reads as vital signs / inference. Two strokes, one shape. Scales
 * cleanly from 20 px to 128 px via viewBox.
 *
 * Props:
 *   size (number): square pixel size of the mark (default 28).
 *   showWordmark (bool): render the wordmark beside the mark (default true).
 *   tone ("mono" | "gradient"): monochrome currentColor or the brand gradient
 *     (default "gradient").
 */
export default function ZenithLogo({ size = 28, showWordmark = true, tone = "gradient" }) {
  const gradId = "zq-grad";
  const stroke = tone === "gradient" ? `url(#${gradId})` : "currentColor";

  return (
    <div className="flex items-center gap-2.5">
      <svg
        width={size}
        height={size}
        viewBox="0 0 32 32"
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
        aria-label="ZenithQuery"
        role="img"
      >
        <defs>
          <linearGradient id={gradId} x1="0" y1="0" x2="32" y2="32" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#a5b4fc" />
            <stop offset="50%" stopColor="#818cf8" />
            <stop offset="100%" stopColor="#6366f1" />
          </linearGradient>
        </defs>

        {/* Precision diamond — rotated square, clinical / target */}
        <path
          d="M16 3.5 L28.5 16 L16 28.5 L3.5 16 Z"
          stroke={stroke}
          strokeWidth="2.3"
          strokeLinejoin="round"
          fill="none"
        />

        {/* Single ECG beat across the horizontal midline — vital signs / inference */}
        <path
          d="M7 16 L12.2 16 L14.2 11.2 L16.4 21.5 L18.6 12 L20.6 16 L25 16"
          stroke={stroke}
          strokeWidth="1.9"
          strokeLinecap="round"
          strokeLinejoin="round"
          fill="none"
        />
      </svg>

      {showWordmark && (
        <span className="text-[17px] font-semibold tracking-tight text-text">
          Zenith<span className="text-text-secondary font-medium">Query</span>
        </span>
      )}
    </div>
  );
}
