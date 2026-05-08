import { requirePayload } from "./requirePayload";
import { renderScore } from "./toScore";

/**
 * ParaphraseStabilityPanel — clean metric display replacing the gauge SVG.
 *
 * Shows retrieval stability score prominently, with a compact paraphrase table.
 * Removes the semicircle gauge which was hard to read at small sizes.
 */
export default function ParaphraseStabilityPanel({ payload }) {
  const check = requirePayload(
    payload,
    ["paraphrases", "retrieval_stability_score", "mean_jaccard", "mean_kendall_tau", "paraphrase_count", "latency_ms"],
    "ParaphraseStabilityPanel"
  );

  if (!check.ok) {
    return (
      <div className="rounded-md border border-danger/40 bg-danger/10 px-3 py-2 text-label text-danger">
        {check.error}
      </div>
    );
  }

  const { paraphrases, retrieval_stability_score, mean_jaccard, mean_kendall_tau, paraphrase_count, latency_ms } = payload;

  return (
    <div className="space-y-3">
      {/* Header */}
      <div className="flex items-baseline justify-between text-metadata text-text-secondary">
        <span>Paraphrase Stability <span className="text-text-muted">({paraphrase_count} paraphrases)</span></span>
        <span className="text-micro text-text-muted font-mono">{latency_ms.toFixed(0)} ms</span>
      </div>

      {/* Key metrics inline */}
      <div className="grid grid-cols-3 gap-3">
        <div className="rounded-lg bg-white/[0.02] border border-[var(--glass-border)] px-3 py-2 text-center">
          <div className="text-micro text-text-muted mb-1">Stability</div>
          <div className="text-body font-mono text-text">{retrieval_stability_score.toFixed(3)}</div>
        </div>
        <div className="rounded-lg bg-white/[0.02] border border-[var(--glass-border)] px-3 py-2 text-center">
          <div className="text-micro text-text-muted mb-1">Jaccard</div>
          <div className="text-body font-mono text-text">{renderScore(mean_jaccard)}</div>
        </div>
        <div className="rounded-lg bg-white/[0.02] border border-[var(--glass-border)] px-3 py-2 text-center">
          <div className="text-micro text-text-muted mb-1">Kendall-τ</div>
          <div className="text-body font-mono text-text">{renderScore(mean_kendall_tau)}</div>
        </div>
      </div>

      {/* Paraphrase table */}
      <div className="overflow-x-auto">
        <table className="w-full text-micro border-collapse">
          <thead>
            <tr className="border-b border-[var(--glass-border)]">
              <th className="text-left py-1.5 pr-3 font-medium text-text-muted">Paraphrase</th>
              <th className="text-right py-1.5 px-2 font-medium text-text-muted whitespace-nowrap">Jaccard</th>
              <th className="text-right py-1.5 pl-2 font-medium text-text-muted whitespace-nowrap">Kendall-τ</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[var(--glass-border)]">
            {paraphrases.map((p, i) => (
              <tr key={i} className="hover:bg-white/[0.01] transition-colors">
                <td className="py-1.5 pr-3 text-text-secondary max-w-[220px] truncate" title={p.paraphrase_text}>
                  {p.paraphrase_text}
                </td>
                <td className="text-right py-1.5 px-2 font-mono text-text-muted">{renderScore(p.jaccard)}</td>
                <td className="text-right py-1.5 pl-2 font-mono text-text-muted">{renderScore(p.kendall_tau)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
