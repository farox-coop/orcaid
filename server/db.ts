import Database from "better-sqlite3";
import { basename } from "node:path";
import * as sqliteVec from "sqlite-vec";
import type { PartLabel } from "../src/modelManifest.ts";

const EMBED_DIM = 1280;

export interface GalleryQuery {
  part: PartLabel;
  embedderRevision: string;
  galleryRevision: string;
}

export interface WhaleMatch {
  whaleId: string;
  rawCosineSimilarity: number;
  referenceCount: number;
  references: { label: string; sha256: string | null }[];
}

function normalize(values: number[]): number[] {
  const norm = Math.sqrt(values.reduce((sum, value) => sum + value * value, 0));
  if (!Number.isFinite(norm) || norm === 0) throw new Error("Embedding must have non-zero norm.");
  return values.map((value) => value / norm);
}

function unpackVector(value: Buffer): number[] {
  if (value.byteLength !== EMBED_DIM * Float32Array.BYTES_PER_ELEMENT) {
    throw new Error("Gallery vector does not match the 1280-d model.");
  }
  const bytes = value.buffer.slice(value.byteOffset, value.byteOffset + value.byteLength);
  return Array.from(new Float32Array(bytes));
}

export class OrcaCatalogue {
  private readonly db: Database.Database;

  constructor(path: string) {
    this.db = new Database(path, { readonly: true, fileMustExist: true });
    sqliteVec.load(this.db);
  }

  compatibleStats(
    embedderRevisionByPart: Record<PartLabel, string>,
    galleryRevision: string,
  ): Record<PartLabel, { vectors: number; individuals: number }> {
    const stats = {} as Record<PartLabel, { vectors: number; individuals: number }>;
    for (const [part, embedderRevision] of Object.entries(embedderRevisionByPart) as [PartLabel, string][]) {
      stats[part] = this.db
        .prepare(
          `SELECT COUNT(*) AS vectors, COUNT(DISTINCT whale_id) AS individuals
           FROM orca_meta
           WHERE part = ? AND model_revision = ? AND gallery_revision = ?`,
        )
        .get(part, embedderRevision, galleryRevision) as { vectors: number; individuals: number };
    }
    return stats;
  }

  identify(embedding: number[], query: GalleryQuery): WhaleMatch[] {
    if (embedding.length !== EMBED_DIM || embedding.some((value) => !Number.isFinite(value))) {
      throw new Error(`Embedding must contain ${EMBED_DIM} finite values.`);
    }
    const queryVector = normalize(embedding);
    const rows = this.db
      .prepare(
        `SELECT m.whale_id AS whaleId, m.source AS source, v.embedding AS embedding
         FROM orca_meta m
         JOIN orca_catalogue_vectors v ON v.id = m.id
         WHERE m.part = ? AND m.model_revision = ? AND m.gallery_revision = ?
         ORDER BY m.whale_id, m.id`,
      )
      .all(query.part, query.embedderRevision, query.galleryRevision) as {
      whaleId: string;
      source: string | null;
      embedding: Buffer;
    }[];

    const byIdentity = new Map<string, { vectors: number[][]; references: WhaleMatch["references"] }>();
    for (const row of rows) {
      const identity = byIdentity.get(row.whaleId) ?? { vectors: [], references: [] };
      identity.vectors.push(normalize(unpackVector(row.embedding)));
      if (row.source) {
        const [label, digest] = basename(row.source.replace(/\\/g, "/")).split("|");
        if (label) {
          identity.references.push({
            label,
            sha256: digest && /^[a-f0-9]{64}$/.test(digest) ? digest : null,
          });
        }
      }
      byIdentity.set(row.whaleId, identity);
    }

    return [...byIdentity.entries()]
      .map(([whaleId, identity]) => {
        const mean = Array.from({ length: EMBED_DIM }, (_, index) =>
          identity.vectors.reduce((sum, vector) => sum + vector[index], 0) / identity.vectors.length,
        );
        const prototype = normalize(mean);
        return {
          whaleId,
          rawCosineSimilarity: prototype.reduce((sum, value, index) => sum + value * queryVector[index], 0),
          referenceCount: identity.vectors.length,
          references: identity.references.slice(0, 3),
        };
      })
      .sort((a, b) => b.rawCosineSimilarity - a.rawCosineSimilarity || a.whaleId.localeCompare(b.whaleId))
      .slice(0, 5);
  }

  close(): void {
    this.db.close();
  }
}
