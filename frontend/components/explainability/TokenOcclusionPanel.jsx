import { requirePayload } from "./requirePayload";

/**
 * TokenOcclusionPanel — renders the answer as a sequence of <span> elements
 * with background opacity proportional to grounding_score.
 *
 * Validates: Requirements 10.1, 10.5, 10.7, 10.8
 */
export default function TokenOcclusionPanel({ payload }) {
  const check = requirePayload(
    payload,
    ["tokens", "base_similarity", "grounding_threshold", "token_count", "latency_ms"],
    "TokenOcclusionPanel"
  );

  if (!check.ok) {
    return (
      <div className="rounded-md border border-danger/40 bg-danger/10 px-3 py-2 text-label text-danger">
        {check.error}
      </div>
    );
  }

  const { tokens, base_similarity, grounding_threshold, token_count, latency_ms } = payload;

  const maxScore = Math.max(...tokens.map((t) => t.grounding_score), 1e-9);

  return (
    <div className="space-y-2">
      <div className="flex items-baseline justify-between text-metadata text-text-secondary">
        <span>Token Occlusion ({token_count} tokens)</span>
        <span>{latency_ms.toFixed(0)} ms</span>
      </div>
      <div className="flex flex-wrap gap-0 rounded-md border border-border/40 p-2 text-label leading-relaxed">
        {tokens.map((t, i) => (
          <span
            key={i}
            style={{
              backgroundColor: `rgba(16,163,127,${Math.min(1, t.grounding_score / maxScore)})`,
            }}
            title={`score: ${t.grounding_score.toFixed(5)}`}
            className="rounded-sm px-[1px]"
          >
            {t.token_text}
          </span>
        ))}
      </div>
      <div className="flex gap-4 text-micro text-text-secondary">
        <span>base similarity={base_similarity.toFixed(4)}</span>
        <span>threshold={grounding_threshold}</span>
      </div>
    </div>
  );
}
