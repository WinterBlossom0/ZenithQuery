/**
 * BarSvg — clean ranked bar list replacing the dense SVG chart.
 *
 * Renders a ranked list of items with proportional fill bars inline.
 * Much more readable than the cramped SVG version at small widths.
 *
 * Props:
 *   values: Array<{ label: string, value: number, se?: number }>
 *   showErrorBars?: boolean (kept for API compat, not used)
 */
export default function BarSvg({ values, showErrorBars = false }) {
  if (!values || values.length === 0) return null;

  const maxAbs = Math.max(...values.map((v) => Math.abs(v.value)), 1e-9);

  // Show top 8 only to avoid wall of text
  const visible = values.slice(0, 8);

  return (
    <div className="space-y-1.5">
      {visible.map((item, i) => {
        const pct = (Math.abs(item.value) / maxAbs) * 100;
        const isNeg = item.value < 0;
        const label =
          item.label.length > 36 ? item.label.slice(0, 35) + "…" : item.label;

        return (
          <div key={i} className="group" title={`${item.label}\nvalue: ${item.value.toFixed(4)}${item.se != null ? `\nSE: ${item.se.toFixed(4)}` : ""}`}>
            <div className="flex items-center justify-between mb-0.5">
              <span className="text-micro text-text-secondary truncate max-w-[75%]">{label}</span>
              <span className={`text-micro font-mono ${isNeg ? "text-danger/70" : "text-text-muted"}`}>
                {item.value.toFixed(3)}
              </span>
            </div>
            <div className="h-1 w-full rounded-full bg-white/[0.04]">
              <div
                className={`h-1 rounded-full transition-all ${isNeg ? "bg-white/20" : "bg-accent/50"}`}
                style={{ width: `${pct}%` }}
              />
            </div>
          </div>
        );
      })}
      {values.length > 8 && (
        <div className="text-micro text-text-muted pt-1">
          +{values.length - 8} more chunks not shown
        </div>
      )}
    </div>
  );
}
