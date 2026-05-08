"use client";

import { Activity, ChevronDown, Loader2 } from "lucide-react";
import { useState } from "react";

const API = process.env.NEXT_PUBLIC_BACKEND_URL || "http://localhost:8000";

export default function BenchmarkPanel() {
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");

  async function run() {
    setLoading(true);
    setError("");
    try {
      const r = await fetch(`${API}/benchmark`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      if (!r.ok) throw new Error(`Error ${r.status}`);
      setResult(await r.json());
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }

  const agg = result?.aggregate;
  const wins = agg?.comparison?.total_wins;

  return (
    <div>
      <button
        onClick={run}
        disabled={loading}
        className="flex w-full items-center justify-center gap-2 rounded-xl border border-[var(--glass-border)] bg-white/[0.02] px-3 py-2 text-secondary font-medium text-text hover:bg-white/[0.06] hover:border-[var(--glass-border-strong)] transition-all duration-150 disabled:opacity-50"
      >
        {loading ? (
          <Loader2 size={14} className="animate-spin text-accent" />
        ) : (
          <Activity size={14} className="text-accent" />
        )}
        <span>{loading ? "Running benchmark..." : "Run benchmark"}</span>
      </button>
      {error && <p className="px-3 mt-2 text-metadata text-danger text-center">{error}</p>}
      {result && (
        <details className="mt-3 rounded-xl border border-[var(--glass-border)] overflow-hidden" open>
          <summary className="flex items-center justify-between px-3 py-2 text-label font-medium text-text bg-white/[0.02] cursor-pointer hover:bg-white/[0.04] transition-colors duration-150">
            <span>Results</span>
            <ChevronDown size={13} className="text-text-secondary" />
          </summary>
          <div className="p-3 space-y-3 bg-white/[0.01]">
            {result.summary && (
              <p className="text-metadata leading-relaxed text-text-secondary">{result.summary}</p>
            )}

            {wins && (
              <div className="flex gap-1.5 text-micro font-mono font-semibold">
                <span
                  className={`px-2 py-0.5 rounded-full ${
                    wins.working_memory > wins.standard
                      ? "bg-success/20 text-success"
                      : "bg-white/[0.04] text-text-secondary"
                  }`}
                >
                  WM {wins.working_memory}
                </span>
                <span
                  className={`px-2 py-0.5 rounded-full ${
                    wins.standard > wins.working_memory
                      ? "bg-warning/20 text-warning"
                      : "bg-white/[0.04] text-text-secondary"
                  }`}
                >
                  STD {wins.standard}
                </span>
                <span className="px-2 py-0.5 rounded-full bg-white/[0.04] text-text-muted">
                  TIE {wins.tie}
                </span>
              </div>
            )}

            {agg && (
              <div className="space-y-1 text-metadata font-mono text-text-secondary">
                <Row
                  label="WM evidence overlap"
                  value={agg.working_memory?.mean_evidence_overlap?.toFixed(3)}
                />
                <Row
                  label="STD evidence overlap"
                  value={agg.standard?.mean_evidence_overlap?.toFixed(3)}
                />
                <Row
                  label="WM source coverage"
                  value={agg.working_memory?.mean_source_coverage?.toFixed(3)}
                />
                <Row
                  label="STD source coverage"
                  value={agg.standard?.mean_source_coverage?.toFixed(3)}
                />
                <Row
                  label="WM latency"
                  value={
                    agg.working_memory?.mean_latency_ms
                      ? `${Math.round(agg.working_memory.mean_latency_ms)}ms`
                      : "—"
                  }
                />
                <Row
                  label="STD latency"
                  value={
                    agg.standard?.mean_latency_ms
                      ? `${Math.round(agg.standard.mean_latency_ms)}ms`
                      : "—"
                  }
                />
                <Row label="Queries" value={result.per_query?.length} />
              </div>
            )}
          </div>
        </details>
      )}
    </div>
  );
}

function Row({ label, value }) {
  return (
    <div className="flex justify-between items-center border-b border-[var(--glass-border)] pb-1 last:border-0 last:pb-0">
      <span>{label}</span>
      <span className="text-text font-medium">{value}</span>
    </div>
  );
}
