import { requirePayload } from "./requirePayload";
import BarSvg from "./svg/BarSvg";

/**
 * NnlsPanel — stacked horizontal bar of normalized NNLS weights plus residual slice.
 *
 * Validates: Requirements 10.1, 10.4, 10.7, 10.8
 */
export default function NnlsPanel({ payload }) {
  const check = requirePayload(
    payload,
    ["chunks", "residual_norm", "latency_ms"],
    "NnlsPanel"
  );

  if (!check.ok) {
    return (
      <div className="rounded-md border border-danger/40 bg-danger/10 px-3 py-2 text-label text-danger">
        {check.error}
      </div>
    );
  }

  const { chunks, residual_norm, latency_ms } = payload;

  // Sort by descending normalized_weight for display
  const sorted = [...chunks].sort((a, b) => b.normalized_weight - a.normalized_weight);

  const values = sorted.map((c) => ({
    label: c.title || c.chunk_id,
    value: c.normalized_weight,
  }));

  // Add residual as a separate entry
  values.push({
    label: `residual (${residual_norm.toFixed(4)})`,
    value: residual_norm,
  });

  return (
    <div className="space-y-2">
      <div className="flex items-baseline justify-between text-metadata text-text-secondary">
        <span>NNLS Decomposition</span>
        <span>{latency_ms.toFixed(0)} ms</span>
      </div>
      <BarSvg values={values} />
      <div className="text-micro text-text-secondary">
        residual norm = {residual_norm.toFixed(4)}
      </div>
    </div>
  );
}
