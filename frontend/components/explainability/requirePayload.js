export function requirePayload(payload, requiredKeys, panelName) {
  if (!payload) {
    return { ok: false, error: `${panelName}: missing payload key in response.explainability` };
  }
  for (const k of requiredKeys) {
    if (payload[k] === undefined) {
      return { ok: false, error: `${panelName}: payload missing required field "${k}"` };
    }
  }
  return { ok: true };
}
