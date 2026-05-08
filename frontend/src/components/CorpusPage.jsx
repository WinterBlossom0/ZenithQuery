"use client";

import { ArrowLeft, ChevronDown, Database, Download, Loader2, RefreshCw } from "lucide-react";
import { useEffect, useState } from "react";

const API = process.env.NEXT_PUBLIC_BACKEND_URL || "http://localhost:8000";

export default function CorpusPage() {
  const [stats, setStats] = useState(null);
  const [updating, setUpdating] = useState(false);
  const [updateResult, setUpdateResult] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    fetch(`${API}/corpus/stats`).then(r => r.json()).then(setStats).catch(() => {});
  }, [updateResult]);

  async function runUpdate() {
    setUpdating(true); setError(""); setUpdateResult(null);
    try {
      const r = await fetch(`${API}/corpus/update`, { method: "POST" });
      if (!r.ok) throw new Error(`Error ${r.status}`);
      setUpdateResult(await r.json());
    } catch (e) { setError(e.message); }
    finally { setUpdating(false); }
  }

  return (
    <main className="min-h-screen bg-bg px-4 py-6">
      <div className="mx-auto max-w-3xl space-y-5">
        <header>
          <a href="/" className="inline-flex items-center gap-1 text-[12px] text-accent-light hover:text-accent transition-colors mb-3">
            <ArrowLeft size={13} /> Back
          </a>
          <h1 className="text-lg font-semibold">Knowledge Base</h1>
          <p className="mt-1 text-[13px] text-text-muted">
            Manage the medical literature corpus. New papers are fetched from PubMed and checked for contradictions against existing sources.
          </p>
        </header>

        {/* Stats */}
        <div className="rounded-xl border border-border bg-bg-surface p-4">
          <h2 className="text-[12px] font-semibold text-text-secondary mb-3 flex items-center gap-2">
            <Database size={13} /> Corpus Statistics
          </h2>
          {stats ? (
            <div className="grid gap-3 sm:grid-cols-3">
              <Stat label="Papers in corpus" value={stats.total_papers} />
              <Stat label="Indexed chunks" value={stats.index_size} />
              <Stat label="Source" value="PubMed" />
            </div>
          ) : (
            <p className="text-[12px] text-text-muted">Loading...</p>
          )}
        </div>

        {/* Update */}
        <div className="rounded-xl border border-border bg-bg-surface p-4 space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-[12px] font-semibold text-text-secondary">Auto-Update</h2>
              <p className="text-[11px] text-text-muted mt-0.5">
                Fetches latest papers, detects contradictions with existing literature, and supersedes outdated findings.
              </p>
            </div>
            <button onClick={runUpdate} disabled={updating} className="flex items-center gap-2 rounded-lg bg-accent px-4 py-2 text-[12px] font-medium text-white hover:bg-accent-hover transition-colors disabled:opacity-50">
              {updating ? <Loader2 size={13} className="animate-spin" /> : <RefreshCw size={13} />}
              {updating ? "Updating..." : "Check for updates"}
            </button>
          </div>
          {error && <p className="text-[12px] text-danger">{error}</p>}
        </div>

        {/* Update results */}
        {updateResult && (
          <div className="rounded-xl border border-border bg-bg-surface p-4 space-y-3 fade-in">
            <h2 className="text-[12px] font-semibold text-text-secondary">Update Report</h2>
            <div className="grid gap-2 sm:grid-cols-2 md:grid-cols-4">
              <Stat label="New papers" value={updateResult.new_papers} />
              <Stat label="Duplicates skipped" value={updateResult.duplicates_skipped} />
              <Stat label="Contradictions found" value={updateResult.contradictions_found} highlight={updateResult.contradictions_found > 0} />
              <Stat label="Papers superseded" value={updateResult.papers_superseded} highlight={updateResult.papers_superseded > 0} />
            </div>

            {updateResult.details?.length > 0 && (
              <details className="rounded-lg border border-border overflow-hidden">
                <summary className="flex items-center justify-between px-3 py-2 text-[11px] font-medium text-text-secondary bg-bg cursor-pointer">
                  <span>Details ({updateResult.details.length})</span>
                  <ChevronDown size={11} />
                </summary>
                <div className="px-3 py-2 bg-bg-surface space-y-1 text-[11px] text-text-muted">
                  {updateResult.details.map((d, i) => <p key={i}>{d}</p>)}
                </div>
              </details>
            )}

            {updateResult.errors?.length > 0 && (
              <details className="rounded-lg border border-danger/20 overflow-hidden">
                <summary className="flex items-center justify-between px-3 py-2 text-[11px] font-medium text-danger bg-danger-dim cursor-pointer">
                  <span>Errors ({updateResult.errors.length})</span>
                  <ChevronDown size={11} />
                </summary>
                <div className="px-3 py-2 bg-bg space-y-1 text-[11px] text-danger/80">
                  {updateResult.errors.map((e, i) => <p key={i}>{e}</p>)}
                </div>
              </details>
            )}

            <p className="text-[10px] text-text-muted">Updated at {updateResult.timestamp}</p>
          </div>
        )}
      </div>
    </main>
  );
}

function Stat({ label, value, highlight = false }) {
  return (
    <div className="rounded-lg border border-border bg-bg px-3 py-2.5">
      <div className="text-[10px] text-text-muted uppercase tracking-wider">{label}</div>
      <div className={`mt-1 text-[14px] font-semibold ${highlight ? "text-warn" : "text-text-secondary"}`}>{value}</div>
    </div>
  );
}
