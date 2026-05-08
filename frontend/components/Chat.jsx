"use client";

import {
  Bot,
  ChevronDown,
  ChevronRight,
  Copy,
  Loader2,
  Menu,
  Plus,
  Settings2,
  Stethoscope,
  Trash2,
  ThumbsDown,
  ThumbsUp,
  Database,
  Brain,
  Sparkles,
  Clock,
  FileText,
  Activity,
} from "lucide-react";
import { useEffect, useRef, useState, useCallback } from "react";

import BenchmarkPanel from "./BenchmarkPanel";
import QueryInput from "./QueryInput";
import ZenithLogo from "./ZenithLogo";
import InfoTooltip from "./InfoTooltip";
import useReveal from "./useReveal";
import { renderScore } from "./explainability/toScore";
import ConfidenceBadge from "./explainability/ConfidenceBadge";
import ShapleyPanel from "./explainability/ShapleyPanel";
import IntegratedEvidencePanel from "./explainability/IntegratedEvidencePanel";
import NnlsPanel from "./explainability/NnlsPanel";
import TokenOcclusionPanel from "./explainability/TokenOcclusionPanel";
import ParaphraseStabilityPanel from "./explainability/ParaphraseStabilityPanel";

const API = process.env.NEXT_PUBLIC_BACKEND_URL || "http://localhost:8000";

export default function Chat() {
  const [messages, setMessages] = useState([]);
  const [sessions, setSessions] = useState([]);
  const [sessionId, setSessionId] = useState(null);
  const [topK, setTopK] = useState(20);
  const [loading, setLoading] = useState(false);
  const [health, setHealth] = useState(null);
  const [error, setError] = useState("");
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [activeQueryId, setActiveQueryId] = useState(null);
  const [runningTool, setRunningTool] = useState(null);
  const scrollRef = useRef(null);

  const refreshSessions = useCallback(async () => {
    try {
      const r = await fetch(`${API}/sessions?limit=50`);
      if (r.ok) {
        const data = await r.json();
        setSessions(data.sessions || []);
      }
    } catch (_) {
      // Sidebar refresh failure is non-fatal; leave existing list.
    }
  }, []);

  useEffect(() => {
    function checkHealth() {
      fetch(`${API}/health`)
        .then((r) => r.json())
        .then(setHealth)
        .catch(() => setHealth(null));
    }
    checkHealth();
    const interval = setInterval(checkHealth, 10000);
    return () => clearInterval(interval);
  }, []);

  useEffect(() => {
    refreshSessions();
    const id = setInterval(refreshSessions, 15000);
    return () => clearInterval(id);
  }, [refreshSessions]);

  useEffect(() => {
    scrollRef.current?.scrollTo({
      top: scrollRef.current.scrollHeight,
      behavior: "smooth",
    });
  }, [messages, loading]);

  async function loadSession(targetId) {
    if (!targetId || targetId === sessionId) return;
    try {
      const r = await fetch(`${API}/session/${targetId}/history`);
      if (!r.ok) throw new Error(`Failed to load session ${targetId}`);
      const data = await r.json();
      const turns = data.turns || [];
      setMessages(
        turns.map((t) => ({
          role: t.role,
          content: t.content,
        }))
      );
      setSessionId(targetId);
      setError("");
    } catch (e) {
      setError(e.message || "Failed to load chat");
    }
  }

  async function deleteSession(targetId) {
    try {
      await fetch(`${API}/session/${targetId}`, { method: "DELETE" });
      if (targetId === sessionId) {
        setMessages([]);
        setSessionId(null);
      }
      await refreshSessions();
    } catch (e) {
      setError(e.message || "Failed to delete chat");
    }
  }

  async function submit(query) {
    setMessages((prev) => [...prev, { role: "user", content: query }]);
    setLoading(true);
    setError("");
    setActiveQueryId(null);
    setRunningTool("router_decide");

    try {
      const r = await fetch(`${API}/diagnose`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query,
          session_id: sessionId,
          top_k: topK % 4 === 0 && topK >= 8 && topK <= 32 ? topK : 20,
          episodic_top_k: 3,
          max_tokens: 8192,
        }),
      });

      if (!r.ok) {
        const d = await r.json().catch(() => ({}));
        const msg =
          typeof d?.detail === "object"
            ? `${d.detail.component ?? "error"}: ${d.detail.message ?? d.detail.error_class ?? "unknown"}`
            : d?.detail || `Error ${r.status}`;
        throw new Error(msg);
      }

      const result = await r.json();
      setActiveQueryId(result.query_id);
      if (result.session_id) setSessionId(result.session_id);

      if (result.route === "rag") {
        setRunningTool("retrieve_knowledge");
        await new Promise((res) => setTimeout(res, 40));
        setRunningTool("generate_diagnosis");
        await new Promise((res) => setTimeout(res, 40));
        setRunningTool("explainability_suite");
      } else {
        setRunningTool("direct_answer");
      }

      const tools = buildToolCalls(result);
      setRunningTool(null);

      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: result.answer, result, tools },
      ]);

      await refreshSessions();
    } catch (e) {
      setError(e.message || "Request failed");
      setRunningTool(null);
    } finally {
      setLoading(false);
    }
  }

  function resetChat() {
    setMessages([]);
    setSessionId(null);
    setError("");
    setActiveQueryId(null);
    setRunningTool(null);
  }

  return (
    <div className="relative flex h-screen overflow-hidden text-text font-sans selection:bg-accent/30">
      {/* Mobile backdrop */}
      {sidebarOpen && (
        <div
          className="fixed inset-0 z-30 bg-black/40 backdrop-blur-sm md:hidden"
          onClick={() => setSidebarOpen(false)}
          aria-hidden="true"
        />
      )}

      {/* Sidebar */}
      <aside
        className={`${
          sidebarOpen ? "translate-x-0" : "-translate-x-full md:translate-x-0"
        } fixed md:relative z-40 h-full w-[260px] flex flex-col glass border-r border-[var(--glass-border)] transition-transform duration-300 ease-out-soft`}
      >
        <div className="p-3">
          <button
            onClick={resetChat}
            className="flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-body font-medium text-text border border-[var(--glass-border)] bg-white/[0.02] hover:bg-white/[0.06] hover:border-[var(--glass-border-strong)] transition-all duration-200"
          >
            <Plus size={17} />
            <span>New chat</span>
          </button>
        </div>

        <div className="flex-1 overflow-y-auto px-3 py-2 scrollbar-thin">
          <div className="mb-2 px-2 text-metadata font-medium text-text-muted uppercase tracking-wider">
            Patients
          </div>
          {sessions.length === 0 ? (
            <div className="px-2 text-secondary text-text-muted">No saved chats</div>
          ) : (
            <div className="space-y-0.5">
              {sessions.map((s) => (
                <div
                  key={s.session_id}
                  className={`group flex items-center gap-1 rounded-lg pr-1 transition-colors duration-150 ${
                    s.session_id === sessionId
                      ? "bg-accent/10 text-text"
                      : "text-text-secondary hover:bg-white/[0.04] hover:text-text"
                  }`}
                >
                  <button
                    onClick={() => loadSession(s.session_id)}
                    className="flex flex-1 min-w-0 items-center gap-2 truncate px-2.5 py-2 text-left text-secondary"
                  >
                    <ChevronRight
                      size={14}
                      className={`shrink-0 ${
                        s.session_id === sessionId
                          ? "text-accent"
                          : "text-text-muted group-hover:text-accent"
                      }`}
                    />
                    <span className="truncate">{s.title || "New chat"}</span>
                  </button>
                  <button
                    onClick={(e) => {
                      e.stopPropagation();
                      deleteSession(s.session_id);
                    }}
                    className="shrink-0 p-1.5 rounded-md text-text-muted opacity-0 group-hover:opacity-100 hover:text-danger hover:bg-danger/10 transition-all"
                    aria-label="Delete chat"
                  >
                    <Trash2 size={13} />
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="border-t border-[var(--glass-border)] p-3">
          <div className="mb-3 rounded-xl border border-[var(--glass-border)] bg-white/[0.02] p-3">
            <div className="mb-2 flex items-center justify-between">
              <span className="text-secondary font-medium text-text">Status</span>
            </div>
            <div className="flex items-center gap-2 text-secondary text-text-secondary">
              <span
                className={`h-2 w-2 rounded-full ${
                  health
                    ? "bg-success shadow-[0_0_8px_rgba(52,211,153,0.6)]"
                    : "bg-danger"
                }`}
              />
              <span>{health ? "System ready" : "Connecting..."}</span>
            </div>
            <div className="mt-1.5 text-metadata text-text-muted">
              {health?.components?.knowledge_retriever?.chunks || 0} chunks indexed
            </div>
          </div>
          <BenchmarkPanel />
        </div>
      </aside>

      {/* Main */}
      <main className="relative flex min-w-0 flex-1 flex-col">
        {/* Glass header */}
        <header className="sticky top-0 z-20 glass border-b border-[var(--glass-border)]">
          <div className="flex items-center justify-between px-4 py-3">
            <div className="flex items-center gap-3">
              <button
                onClick={() => setSidebarOpen((v) => !v)}
                className="rounded-lg p-2 text-text-secondary hover:bg-white/[0.06] hover:text-text transition-colors duration-150 md:hidden"
                aria-label="Toggle sidebar"
              >
                <Menu size={18} />
              </button>
              <ZenithLogo size={26} />
              <ConnectionStatus health={health} />
            </div>

            <div className="flex items-center gap-2">
              <button
                onClick={() => setSettingsOpen((v) => !v)}
                className="inline-flex items-center gap-2 rounded-full border border-[var(--glass-border)] bg-white/[0.03] px-3 py-1.5 text-label font-medium text-text hover:bg-white/[0.06] hover:border-[var(--glass-border-strong)] transition-all duration-150"
              >
                <Settings2 size={13} />
                <span className="hidden sm:inline">Retrieval</span>
                <span className="rounded-full bg-accent/15 px-2 py-0.5 font-mono text-metadata text-accent">
                  k={topK}
                </span>
              </button>
            </div>
          </div>
        </header>

        {settingsOpen && (
          <div className="absolute right-4 top-16 z-30 w-72 rounded-2xl glass-strong p-5 animate-fade-in">
            <div className="mb-4 flex items-center justify-between">
              <span className="text-secondary font-semibold text-text flex items-center gap-2">
                Retrieval depth
                <InfoTooltip text="Controls how many evidence chunks are retrieved from the medical knowledge base. Higher values (20-32) give broader coverage but increase latency. Lower values (8-12) are faster but may miss relevant evidence." />
              </span>
              <span className="font-mono text-body font-semibold text-accent">{topK}</span>
            </div>
            <input
              type="range"
              min="8"
              max="32"
              step="4"
              value={topK}
              onChange={(e) => {
                const v = Number(e.target.value);
                if (v % 4 === 0 && v >= 8 && v <= 32) setTopK(v);
              }}
              className="mb-3 w-full"
            />
            <p className="text-label text-text-muted leading-snug">
              Higher values increase evidence coverage at the cost of latency.
            </p>
          </div>
        )}

        {/* Scroll area */}
        <section
          ref={scrollRef}
          className="flex-1 overflow-y-auto scrollbar-thin scroll-smooth pb-40"
        >
          {messages.length === 0 ? (
            <EmptyState onPick={submit} />
          ) : (
            <div className="pt-8 flex flex-col gap-8">
              {messages.map((m, i) => (
                <Message key={`${m.role}-${i}`} message={m} />
              ))}

              {loading && runningTool && <RunningIndicator tool={runningTool} />}

              {error && <ErrorBanner message={error} />}
            </div>
          )}
        </section>

        <QueryInput disabled={loading} onSubmit={submit} />
      </main>
    </div>
  );
}

/* ─────────────── Subcomponents ─────────────── */

function EmptyState({ onPick }) {
  return (
    <div className="mx-auto flex h-full w-full max-w-3xl flex-col items-center justify-center px-4 md:px-6">
      <div className="mb-8 flex items-center justify-center">
        <div className="relative">
          <div className="absolute inset-0 rounded-3xl bg-accent/20 blur-2xl" aria-hidden="true" />
          <div className="relative rounded-3xl glass-strong p-5">
            <ZenithLogo size={44} showWordmark={false} />
          </div>
        </div>
      </div>
      <h2 className="text-3xl font-semibold gradient-text tracking-tight text-center">
        How can I help you?
      </h2>
    </div>
  );
}

function StarterCard({ prompt, index, onPick }) {
  const ref = useReveal();
  const Icon = prompt.icon;
  return (
    <button
      ref={ref}
      data-reveal
      data-reveal-delay={index}
      onClick={() => onPick(prompt.query)}
      className="group text-left rounded-2xl glass p-4 hover:border-[var(--glass-border-strong)] hover:bg-white/[0.04] transition-all duration-200 ease-out-soft"
    >
      <Icon size={16} className="mb-3 text-accent" />
      <div className="text-label font-semibold text-text mb-1">{prompt.title}</div>
      <div className="text-metadata text-text-secondary leading-snug line-clamp-2">{prompt.query}</div>
    </button>
  );
}

function RunningIndicator({ tool }) {
  return (
    <div className="mx-auto w-full max-w-3xl px-4 md:px-6 animate-fade-in">
      <div className="inline-flex items-center gap-2.5 rounded-full glass px-3.5 py-2">
        <Loader2 size={13} className="animate-spin text-accent" />
        <span className="text-secondary font-medium text-text-secondary">{humanize(tool)}</span>
      </div>
    </div>
  );
}

function ErrorBanner({ message }) {
  return (
    <div className="mx-auto w-full max-w-3xl px-4 md:px-6 py-2 animate-fade-in">
      <div className="rounded-xl border border-danger/30 bg-danger/10 px-4 py-3 text-body text-danger">
        {message}
      </div>
    </div>
  );
}

function ConnectionStatus({ health }) {
  const ok = !!health;
  return (
    <div
      className={`hidden sm:flex items-center gap-1.5 px-2.5 py-1 rounded-full text-metadata font-medium border ${
        ok
          ? "border-success/30 bg-success/10 text-success"
          : "border-danger/30 bg-danger/10 text-danger animate-pulse"
      }`}
    >
      <span className={`w-1.5 h-1.5 rounded-full ${ok ? "bg-success" : "bg-danger"}`} />
      {ok ? "Connected" : "Offline"}
    </div>
  );
}

/* ─────────────── Message ─────────────── */

function Message({ message }) {
  const [expandedTool, setExpandedTool] = useState(null);
  const ref = useReveal();

  if (message.role === "user") {
    return (
      <div ref={ref} data-reveal className="mx-auto w-full max-w-3xl px-4 md:px-6">
        <div className="flex flex-col items-end gap-2">
          <div className="max-w-[85%] rounded-2xl glass-subtle px-5 py-3 text-body text-text">
            {message.content}
          </div>
        </div>
      </div>
    );
  }

  const r = message.result;
  const tools = message.tools || [];

  return (
    <div ref={ref} data-reveal className="mx-auto w-full max-w-3xl px-4 md:px-6">
      <div className="flex gap-4">
        <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-xl bg-accent/15 border border-accent/30">
          <Bot size={16} className="text-accent" />
        </div>
        <div className="flex-1 min-w-0">
          {tools.length > 0 && (
            <div className="mb-4 flex flex-wrap items-start gap-2">
              {tools.map((tool, i) => (
                <ToolChip
                  key={i}
                  tool={tool}
                  expanded={expandedTool === i}
                  onToggle={() => setExpandedTool(expandedTool === i ? null : i)}
                />
              ))}
            </div>
          )}

          <div className="prose prose-invert max-w-none text-body leading-relaxed text-text prose-p:my-3 prose-pre:bg-surface-raised prose-pre:border prose-pre:border-border prose-pre:rounded-xl prose-code:font-mono prose-code:text-accent">
            <p className="whitespace-pre-wrap">{message.content}</p>
          </div>

          {r?.hypotheses && <HypothesesSection hypotheses={r.hypotheses} />}
          {r?.verification && (
            <VerificationSection verification={r.verification} explainability={r.explainability} />
          )}
          {r?.evidence?.knowledge_base?.length > 0 && (
            <SourcesSection sources={r.evidence.knowledge_base} />
          )}
          {r?.evidence?.episodic_cases?.length > 0 && (
            <EpisodicSection cases={r.evidence.episodic_cases} />
          )}
          {r && <MetaRow result={r} />}
          <ActionBar />
        </div>
      </div>
    </div>
  );
}

function ToolChip({ tool, expanded, onToggle }) {
  const Icon = tool.icon || Bot;
  return (
    <div>
      <button
        onClick={onToggle}
        className="flex items-center gap-1.5 rounded-full glass-subtle px-2.5 py-1 hover:bg-white/[0.06] transition-all duration-150"
      >
        <Icon size={12} className="text-accent" />
        <span className="text-metadata font-mono text-text-secondary">{tool.name}</span>
        {tool.duration_ms && (
          <span className="text-micro text-text-muted">
            {(tool.duration_ms / 1000).toFixed(1)}s
          </span>
        )}
        <ChevronDown
          size={10}
          className={`text-text-muted transition-transform duration-200 ${
            expanded ? "rotate-180" : ""
          }`}
        />
      </button>
      {expanded && <ToolCallDetails tool={tool} />}
    </div>
  );
}

function ToolCallDetails({ tool }) {
  if (!tool.output) return null;
  return (
    <div className="mt-2 ml-4 space-y-1 text-metadata font-mono text-text-muted animate-fade-in">
      {tool.output.found !== undefined && (
        <div>
          <span className="text-text-muted">found:</span> {tool.output.found} sources
        </div>
      )}
      {tool.output.sources?.map((s, i) => (
        <div key={i} className="pl-2">
          <span className="text-text-secondary">[{s.id}]</span> {s.title}
          <span className="text-accent ml-2">score: {s.score}</span>
        </div>
      ))}
      {tool.output.answer_length !== undefined && (
        <div>
          <span className="text-text-muted">answer_tokens:</span> {tool.output.answer_length}
        </div>
      )}
    </div>
  );
}

function HypothesesSection({ hypotheses }) {
  const ref = useReveal();
  const h1 = hypotheses.suspected;
  const h2 = hypotheses.dangerous_mimic;
  return (
    <details ref={ref} data-reveal className="mt-5 group" open>
      <summary className="flex items-center gap-2 cursor-pointer list-none text-label font-semibold text-text">
        <ChevronDown
          size={14}
          className="text-text-secondary group-open:rotate-180 transition-transform duration-200"
        />
        Differential diagnoses
        <InfoTooltip text="The system generates two competing hypotheses: a primary suspected diagnosis (H1) and a dangerous mimic (H2) that must be ruled out. Confidence scores reflect how well the evidence supports each." />
      </summary>
      <div className="mt-3 space-y-3">
        {h1?.diagnosis && (
          <HypothesisCard
            label="Suspected (H1)"
            diagnosis={h1.diagnosis}
            confidence={h1.confidence}
            rationale={h1.rationale}
            keyFeatures={h1.key_features}
          />
        )}
        {h2?.diagnosis && (
          <HypothesisCard
            label="Dangerous Mimic (H2)"
            diagnosis={h2.diagnosis}
            confidence={h2.confidence}
            rationale={h2.rationale}
            keyFeatures={h2.key_features}
          />
        )}
      </div>
    </details>
  );
}

function HypothesisCard({ label, diagnosis, confidence, rationale, keyFeatures }) {
  return (
    <div className="rounded-2xl border border-[var(--glass-border)] bg-white/[0.02] p-5 backdrop-blur-md transition-all hover:border-[var(--glass-border-strong)] hover:bg-white/[0.04]">
      <div className="flex items-start justify-between mb-4">
        <div>
          <div className="text-metadata font-semibold uppercase tracking-widest text-text-muted mb-1.5 flex items-center gap-2">
            <Activity size={12} className="text-accent" />
            {label}
          </div>
          <div className="text-xl font-medium text-text tracking-tight">{diagnosis}</div>
        </div>
        <div className="flex flex-col items-end">
          <div className="text-metadata text-text-muted mb-1 uppercase tracking-widest">Confidence</div>
          <div className="text-label font-mono font-medium text-text bg-white/[0.04] border border-[var(--glass-border)] px-2.5 py-1 rounded-md shadow-sm">
            {(Number(confidence) || 0).toFixed(2)}
          </div>
        </div>
      </div>
      {rationale && (
        <div className="text-secondary text-text-secondary mb-3 leading-relaxed border-l-2 border-accent/30 pl-3">
          {rationale}
        </div>
      )}
      {keyFeatures?.length > 0 && (
        <div className="flex flex-wrap gap-1.5 mt-4">
          {keyFeatures.slice(0, 5).map((f, i) => (
            <span
              key={i}
              className="text-micro px-2.5 py-1 rounded-md bg-white/[0.02] border border-[var(--glass-border)] text-text-muted hover:text-text-secondary transition-colors"
            >
              {f}
            </span>
          ))}
        </div>
      )}
    </div>
  );
}

function VerificationSection({ verification, explainability }) {
  const ref = useReveal();
  const fl = verification?.factoid_level;
  const gm = verification?.grounding_metric;
  const cr = verification?.credibility;

  return (
    <details ref={ref} data-reveal className="mt-5 group" open>
      <summary className="flex items-center gap-2 cursor-pointer list-none text-label font-semibold text-text">
        <ChevronDown
          size={14}
          className="text-text-secondary group-open:rotate-180 transition-transform duration-200"
        />
        Verification &amp; explainability
        <InfoTooltip text="Factoid verification checks each claim against retrieved evidence. Grounding measures term overlap with evidence. Credibility measures how much the answer diverges from lower-quality evidence variants." />
      </summary>

      {/* ── Compact metric grid ── */}
      <div className="mt-3 rounded-2xl border border-[var(--glass-border)] bg-white/[0.015] overflow-hidden">
        {/* Header */}
        <div className="grid grid-cols-3 border-b border-[var(--glass-border)] px-4 py-2">
          <span className="text-micro font-semibold uppercase tracking-widest text-text-muted">Metric</span>
          <span className="text-micro font-semibold uppercase tracking-widest text-text-muted text-center">Score</span>
          <span className="text-micro font-semibold uppercase tracking-widest text-text-muted text-right">Detail</span>
        </div>

        {/* Factoid evidence support */}
        {fl && (
          <div className="grid grid-cols-3 items-center px-4 py-3 border-b border-[var(--glass-border)] hover:bg-white/[0.02] transition-colors">
            <div className="flex items-center gap-2">
              <span className="text-secondary text-text-secondary">Evidence support</span>
              <InfoTooltip text="Fraction of answer claims verified against retrieved evidence." />
            </div>
            <div className="text-center font-mono text-body text-text">
              {((Number(fl.grounding_rate) || 0) * 100).toFixed(0)}%
            </div>
            <div className="text-right flex items-center justify-end gap-2">
              <span className="text-micro text-text-muted font-mono">{fl.factoid_count || 0} claims</span>
              <ConfidenceBadge tier={fl.summary_confidence} />
            </div>
          </div>
        )}

        {/* Grounding score */}
        {gm && (
          <div className="grid grid-cols-3 items-center px-4 py-3 border-b border-[var(--glass-border)] hover:bg-white/[0.02] transition-colors">
            <div className="flex items-center gap-2">
              <span className="text-secondary text-text-secondary">Grounding</span>
              <InfoTooltip text="Jaccard overlap of LLM-extracted medical terms between the answer and top evidence. Numeric terms use 50% unigram + 50% bigram." />
            </div>
            <div className="text-center font-mono text-body text-text">
              {((Number(gm.score) || 0) * 100).toFixed(1)}%
            </div>
            <div className="text-right font-mono text-micro text-text-muted leading-snug">
              <span>uni {((Number(gm.unigram_jaccard) || 0) * 100).toFixed(0)}%</span>
              <span className="mx-1.5 opacity-30">·</span>
              <span>num {((Number(gm.numeric_jaccard) || 0) * 100).toFixed(0)}%</span>
            </div>
          </div>
        )}

        {/* Credibility score */}
        {cr && (
          <div className="grid grid-cols-3 items-center px-4 py-3 hover:bg-white/[0.02] transition-colors">
            <div className="flex items-center gap-2">
              <span className="text-secondary text-text-secondary">Credibility</span>
              <InfoTooltip text="Cross-quartile divergence: how much the answer changes when evidence quality degrades. Higher = more grounded in top evidence." />
            </div>
            <div className="text-center font-mono text-body text-text">
              {((Number(cr.xscore) || 0) * 100).toFixed(1)}%
            </div>
            <div className="text-right font-mono text-micro text-text-muted">
              {["g1","g2","g3","g4"].map((g, i) => (
                <span key={g}>
                  {g} {((Number(cr[g]) || 0) * 100).toFixed(0)}%
                  {i < 3 && <span className="mx-1 opacity-30">·</span>}
                </span>
              ))}
            </div>
          </div>
        )}
      </div>

      {/* ── Explainability panels ── */}
      {explainability && (
        <div className="mt-3 space-y-3">
          <PanelWrap>
            <ShapleyPanel payload={explainability.shapley} />
          </PanelWrap>
          <PanelWrap>
            <IntegratedEvidencePanel payload={explainability.integrated_evidence} />
          </PanelWrap>
          <PanelWrap>
            <NnlsPanel payload={explainability.nnls_decomposition} />
          </PanelWrap>
          <PanelWrap>
            <TokenOcclusionPanel payload={explainability.token_occlusion} />
          </PanelWrap>
          <PanelWrap>
            <ParaphraseStabilityPanel payload={explainability.paraphrase_stability} />
          </PanelWrap>
        </div>
      )}
    </details>
  );
}

function PanelWrap({ children }) {
  const ref = useReveal();
  return (
    <div ref={ref} data-reveal className="rounded-2xl glass-subtle p-4">
      {children}
    </div>
  );
}

function SourcesSection({ sources }) {
  const ref = useReveal();
  return (
    <div ref={ref} data-reveal className="mt-5 rounded-2xl glass-subtle overflow-hidden">
      <div className="flex items-center gap-2 px-4 py-2.5 border-b border-[var(--glass-border)]">
        <FileText size={14} className="text-accent" />
        <span className="text-label font-semibold text-text">
          Retrieved evidence ({sources.length})
        </span>
        <InfoTooltip text="These are the peer-reviewed medical documents retrieved from the PubMed knowledge base that the model used to generate its answer. Relevance scores indicate how closely each source matches your query." />
      </div>
      <div className="divide-y divide-[var(--glass-border)] max-h-72 overflow-y-auto scrollbar-thin">
        {sources.map((c, i) => (
          <div key={c.chunk_id || i} className="px-4 py-3 hover:bg-white/[0.02] transition-colors">
            <div className="flex items-start gap-3">
              <span className="shrink-0 flex h-6 w-6 items-center justify-center rounded-md bg-white/[0.04] border border-[var(--glass-border)] text-micro font-semibold text-text-secondary">
                {i + 1}
              </span>
              <div className="flex-1 min-w-0">
                <div className="text-secondary font-medium text-text line-clamp-1">
                  {c.title || c.text?.slice(0, 60)}
                </div>
                <div className="text-metadata text-text-secondary mt-1 line-clamp-2 leading-relaxed">
                  {c.text}
                </div>
                {c.score !== undefined && (
                  <div className="text-micro text-accent mt-1.5 font-mono">
                    relevance: {renderScore(c.score)}
                  </div>
                )}
              </div>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

function EpisodicSection({ cases }) {
  const ref = useReveal();
  return (
    <div ref={ref} data-reveal className="mt-4 rounded-2xl border border-warning/20 bg-warning/5 p-4">
      <div className="flex items-center gap-2 mb-2">
        <Brain size={14} className="text-warning" />
        <span className="text-label font-semibold text-text">
          Similar past cases ({cases.length})
        </span>
        <InfoTooltip text="These are previously resolved patient cases from episodic memory that share similar symptoms or presentations. They help the model learn from past diagnostic outcomes." />
      </div>
      <div className="flex flex-wrap gap-2">
        {cases.map((c, i) => (
          <span
            key={i}
            className="text-metadata px-2.5 py-1 rounded-full bg-white/[0.04] border border-[var(--glass-border)] text-text-secondary"
          >
            {c.final_diagnosis || c.diagnosis || `Case ${i + 1}`}
          </span>
        ))}
      </div>
    </div>
  );
}

function MetaRow({ result }) {
  const kb = result.evidence?.knowledge_base?.length || 0;
  const ep = result.evidence?.episodic_cases?.length || 0;
  const turbo = result.performance?.turbo_quant;
  return (
    <div className="mt-4 flex flex-wrap items-center gap-2 text-label">
      <MetaChip icon={Database} tone="accent" label={`${kb} sources`} />
      {ep > 0 && <MetaChip icon={Brain} tone="warning" label={`${ep} similar`} />}
      <MetaChip
        icon={Clock}
        tone="muted"
        label={`${(result.performance?.total_latency_ms / 1000).toFixed(2)}s`}
      />
      {turbo && (
        <MetaChip
          icon={Sparkles}
          tone="accent"
          label={`TurboQuant ${turbo.compression_ratio}×`}
        />
      )}
    </div>
  );
}

function MetaChip({ icon: Icon, tone, label }) {
  const toneMap = {
    accent: "text-accent border-accent/20 bg-accent/5",
    warning: "text-warning border-warning/20 bg-warning/5",
    muted: "text-text-secondary border-[var(--glass-border)] bg-white/[0.02]",
  };
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 ${toneMap[tone]}`}>
      <Icon size={11} />
      {label}
    </span>
  );
}

function ActionBar() {
  return (
    <div className="mt-3 flex items-center gap-1">
      <ActionButton icon={Copy} label="Copy" />
      <ActionButton icon={ThumbsUp} label="Good response" tone="success" />
      <ActionButton icon={ThumbsDown} label="Bad response" tone="danger" />
    </div>
  );
}

function ActionButton({ icon: Icon, label, tone }) {
  const hoverTone =
    tone === "success"
      ? "hover:text-success"
      : tone === "danger"
      ? "hover:text-danger"
      : "hover:text-text";
  return (
    <button
      aria-label={label}
      className={`p-2 rounded-lg text-text-muted hover:bg-white/[0.06] ${hoverTone} transition-colors duration-150`}
    >
      <Icon size={14} />
    </button>
  );
}

/* ─────────────── Helpers ─────────────── */

function buildToolCalls(result) {
  const tools = [];
  tools.push({
    name: result.route === "direct" ? "route_to_direct" : "route_to_rag",
    icon: result.route === "direct" ? Sparkles : Database,
    output: { decision: result.route, reason: result.performance?.router_reason || "N/A" },
  });

  if (result.route === "rag") {
    const kb = result.evidence?.knowledge_base || [];
    if (kb.length > 0) {
      tools.push({
        name: "search_knowledge",
        icon: Database,
        duration_ms: result.performance?.total_latency_ms,
        output: {
          found: kb.length,
          sources: kb.slice(0, 8).map((c, i) => ({
            id: c.chunk_id || `src-${i}`,
            title: c.title || c.text?.slice(0, 50) || "Source",
            score: renderScore(c.score ?? c.discriminative_score),
          })),
        },
      });
    }

    const h1 = result.hypotheses?.suspected;
    const h2 = result.hypotheses?.dangerous_mimic;
    if (h1 || h2) {
      tools.push({
        name: "competing_hypotheses",
        icon: Brain,
        output: {
          suspected: h1?.diagnosis || "?",
          mimic: h2?.diagnosis || "?",
        },
      });
    }
  }

  tools.push({
    name: "generate_answer",
    icon: Sparkles,
    output: {
      answer_length: result.answer?.length || 0,
    },
  });

  return tools;
}

function humanize(tool) {
  const map = {
    router_decide: "Routing query",
    retrieve_knowledge: "Searching medical knowledge",
    generate_diagnosis: "Generating diagnosis",
    explainability_suite: "Computing explanations",
    direct_answer: "Answering directly",
  };
  return map[tool] || tool;
}
