// Client for the sqlite-vec catalogue API (server/server.ts).
const API_BASE = import.meta.env.VITE_API_BASE ?? "http://localhost:8787";

export interface WhaleMatch {
  whaleId: string;
  bestSimilarity: number;
  meanSimilarity: number;
  votes: number;
}

/** Store a crop's embedding under a known individual. */
export async function enroll(
  whaleId: string,
  part: string,
  embedding: Float32Array,
): Promise<{ id: number; vectors: number; individuals: number }> {
  const res = await fetch(`${API_BASE}/enroll`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ whaleId, part, embedding: Array.from(embedding) }),
  });
  if (!res.ok) throw new Error((await res.json()).error ?? res.statusText);
  return res.json();
}

/** Ask the catalogue which known individuals best match this embedding. */
export async function identify(embedding: Float32Array, k = 20): Promise<WhaleMatch[]> {
  const res = await fetch(`${API_BASE}/identify`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ embedding: Array.from(embedding), k }),
  });
  if (!res.ok) throw new Error((await res.json()).error ?? res.statusText);
  return (await res.json()).matches;
}
