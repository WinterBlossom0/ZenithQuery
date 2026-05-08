export function toScore(v) {
  if (v === null || v === undefined) return null;
  const n = typeof v === "number" ? v : Number(v);
  return Number.isFinite(n) ? n : null;
}

export function renderScore(v, digits = 3) {
  const n = toScore(v);
  return n === null ? "—" : n.toFixed(digits);
}
