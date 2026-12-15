import type { PartLabel } from "./modelManifest.ts";

const API_BASE = import.meta.env.VITE_API_BASE ?? "http://127.0.0.1:8787";

export interface WhaleMatch {
  whaleId: string;
  rawCosineSimilarity: number;
  referenceCount: number;
  references: { label: string; sha256: string | null }[];
}

export interface CatalogueRevision {
  part: PartLabel;
  embedderRevision: string;
  galleryRevision: string;
}

export async function identify(
  embedding: Float32Array,
  revision: CatalogueRevision,
): Promise<WhaleMatch[]> {
  const response = await fetch(`${API_BASE}/identify`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ...revision, embedding: Array.from(embedding) }),
  });
  const body = (await response.json()) as { error?: string; matches?: WhaleMatch[] };
  if (!response.ok) throw new Error(body.error ?? response.statusText);
  if (!Array.isArray(body.matches)) throw new Error("The catalogue returned an invalid response.");
  return body.matches;
}
