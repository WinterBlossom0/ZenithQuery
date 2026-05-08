import { requirePayload } from "./requirePayload";
import BarSvg from "./svg/BarSvg";

/**
 * ShapleyPanel — horizontal bar chart of per-chunk Shapley values.
 *
 * Renders bars ordered by descending |shapley_value| with error bars from standard_error.
 * Each bar tooltip shows chunk title, value, and SE.
 *
 * Validates: Requirements 10.1, 10.2, 10.7, 10.8
 */
export default function ShapleyPanel({ payload }) {
  const check = requirePayload(
    payload,
    ["chunks", "value_empty", "value_full", "max_standard_error", "sample_count", "seed", "latency_ms"],
    "ShapleyPanel"
  );

  if (!check.ok) {
    return (
      <div className="rounded-md border border-danger/40 bg-danger/10 px-3 py-2 text-label text-danger">
        {check.error}
      </div>
    );
  }

  const { chunks, value_empty, value_full, max_standard_error, sample_count, seed, latency_ms } = payload;

  // Sort by descending |shapley_value| (should already be sorted, but enforce)
  const sorted = [...chunks].sort((a, b) => Math.abs(b.shapley_value) - Math.abs(a.shapley_value));

  const values = sorted.map((c) => ({
    label: c.title || c.chunk_id,
    value: c.shapley_value,
    se: c.standard_error,
  }));

  return (
    <div className="space-y-2">
      <div className="flex items-baseline justify-between text-metadata text-text-secondary">
        <span>Shapley Attribution ({sample_count} samples, seed={seed})</span>
        <span>{latency_ms.toFixed(0)} ms</span>
      </div>
      <BarSvg values={values} showErrorBars />
      <div className="flex gap-4 text-micro text-text-secondary">
        <span>v(∅)={value_empty.toFixed(4)}</span>
        <span>v(full)={value_full.toFixed(4)}</span>
        <span>max SE={max_standard_error.toFixed(4)}</span>
      </div>
    </div>
  );
}
