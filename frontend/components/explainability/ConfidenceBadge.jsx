export default function ConfidenceBadge({ tier }) {
  const map = {
    GROUNDED:           { label: "Grounded",           className: "bg-success/20 text-success" },
    PARTIALLY_GROUNDED: { label: "Partially Grounded", className: "bg-warning/20 text-warning" },
    UNGROUNDED:         { label: "Ungrounded",         className: "bg-danger/20 text-danger" },
  };
  const v = map[tier];
  if (!v) return <span className="text-text-secondary">—</span>;
  return <span className={`px-2 py-0.5 rounded text-metadata font-bold ${v.className}`}>{v.label}</span>;
}
