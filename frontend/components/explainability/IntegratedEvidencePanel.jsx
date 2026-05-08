import { requirePayload } from "./requirePayload";

/**
 * IntegratedEvidencePanel — clean step table replacing the cluttered polyline SVG.
 *
 * Shows the top contributing chunks in a compact ranked list with
 * entry step and path contribution, no overlapping axis labels.
 */
export default function IntegratedEvidencePanel({ payload }) {
  const check = requirePayload(
    payload,
    ["chunks", "target_distance", "completeness_residual", "step_count", "latency_ms"],
    "IntegratedEvidencePanel"
  );

  if (!check.ok) {
    return (
      <div className="rounded-md border border-danger/40 bg-danger/10 px-3 py-2 text-label text-danger">
        {check.error}
      </div>
    );
  }

  const { chunks, target_distance, completeness_residual, step_count, latency_ms } = payload;

  // Sort by path_contribution descending for display
  const sorted = [...chunks]
    .sort((a, b) => b.path_contribution - a.path_contribution)
    .slice(0, 8);

  const maxContrib = Math.max(...sorted.map((c) => c.path_contribution), 1e-9);

  return (
    <div className="space-y-3">
      {/* Header */}
      <div className="flex items-baseline justify-between text-metadata text-text-secondary">
        <span>Integrated Evidence Path <span className="text-text-muted">({step_count} steps)</span></span>
        <span className="text-micro text-text-muted font-mono">{latency_ms.toFixed(0)} ms</span>
      </div>

      {/* Ranked contribution list */}
      <div className="space-y-1.5">
        {sorted.map((c, i) => {
          const pct = (c.path_contribution / maxContrib) * 100;
          const label = (c.title || c.chunk_id);
          const displayLabel = label.length > 40 ? label.slice(0, 39) + "…" : label;
          return (
            <div key={i} title={`Step ${c.entry_step} · contribution: ${c.path_contribution.toFixed(4)}`}>
              <div className="flex items-center justify-between mb-0.5">
                <span className="text-micro text-text-secondary truncate max-w-[75%]">{displayLabel}</span>
                <span className="text-micro font-mono text-text-muted shrink-0 ml-2">
                  step {c.entry_step} · {c.path_contribution.toFixed(3)}
                </span>
              </div>
              <div className="h-1 w-full rounded-full bg-white/[0.04]">
                <div
                  className="h-1 rounded-full bg-accent/50"
                  style={{ width: `${pct}%` }}
                />
              </div>
            </div>
          );
        })}
        {chunks.length > 8 && (
          <div className="text-micro text-text-muted pt-1">+{chunks.length - 8} more</div>
        )}
      </div>

      {/* Footer stats */}
      <div className="flex gap-4 text-micro text-text-muted font-mono pt-1 border-t border-[var(--glass-border)]">
        <span>target dist: {target_distance.toFixed(4)}</span>
        <span>residual: {completeness_residual.toFixed(6)}</span>
      </div>
    </div>
  );
}
