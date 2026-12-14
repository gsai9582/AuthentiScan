const API_BASE = (import.meta.env.VITE_API_BASE || "http://127.0.0.1:8000").replace(/\/$/, "");
const HISTORY_KEY = "authentiscan.history-key.v1";
let sessionKey;

function historyKey() {
  if (sessionKey) return sessionKey;
  try {
    const saved = localStorage.getItem(HISTORY_KEY);
    if (/^[a-f0-9]{64}$/.test(saved || "")) return (sessionKey = saved);
  } catch {
    // Storage can be unavailable in private browser contexts.
  }
  const bytes = globalThis.crypto.getRandomValues(new Uint8Array(32));
  sessionKey = Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
  try {
    localStorage.setItem(HISTORY_KEY, sessionKey);
  } catch {
    // History remains available only until the page reloads.
  }
  return sessionKey;
}

async function api(path, options = {}, includeKey = true) {
  const headers = new Headers(options.headers);
  if (includeKey) headers.set("Authorization", `Bearer ${historyKey()}`);
  const res = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers,
    cache: "no-store",
    signal: options.signal ?? AbortSignal.timeout(120_000),
  });
  const data = await res.json().catch(() => null);
  if (!res.ok) {
    const detail = typeof data?.detail === "string" ? data.detail : null;
    throw new Error(detail || `AuthentiScan API returned HTTP ${res.status}.`);
  }
  if (data === null) throw new Error("The analysis service returned an unexpected response.");
  return data;
}

export const fetchPredictions = () => api("/predictions");
export const fetchHealth = () => api("/health", {}, false);
export const fetchPredictionById = (id) => api(`/predictions/${id}`);

export function predictVideo(file) {
  const form = new FormData();
  form.append("file", file);
  return api("/predict/video", { method: "POST", body: form });
}
