import Database from "better-sqlite3";
import * as sqliteVec from "sqlite-vec";

export const EMBED_DIM = 1280; // EfficientNet-B0 pooled feature size

export interface CatalogueEntry {
  whaleId: string;
  part: string;
  embedding: number[] | Float32Array;
  source?: string;
}

export interface WhaleMatch {
  whaleId: string;
  /** Best cosine similarity (1 = identical) among this whale's crops in the top-k. */
  bestSimilarity: number;
  /** Mean similarity across this whale's crops in the top-k. */
  meanSimilarity: number;
  /** How many of the top-k neighbours belong to this whale. */
  votes: number;
}

/** Pack a vector into the little-endian float32 BLOB that sqlite-vec expects. */
function toBlob(embedding: number[] | Float32Array): Buffer {
  const f32 = embedding instanceof Float32Array ? embedding : Float32Array.from(embedding);
  if (f32.length !== EMBED_DIM) {
    throw new Error(`Expected ${EMBED_DIM}-d embedding, got ${f32.length}`);
  }
  return Buffer.from(f32.buffer, f32.byteOffset, f32.byteLength);
}

export class OrcaCatalogue {
  private db: Database.Database;

  constructor(path = "orca.db") {
    this.db = new Database(path);
    sqliteVec.load(this.db);
    this.db.pragma("journal_mode = WAL");

    // vec0 virtual table holds the vectors; distance_metric=cosine so the
    // reported `distance` is cosine distance (similarity = 1 - distance).
    this.db.exec(`
      CREATE VIRTUAL TABLE IF NOT EXISTS orca_vec USING vec0(
        embedding float[${EMBED_DIM}] distance_metric=cosine
      );
      CREATE TABLE IF NOT EXISTS orca_meta(
        id       INTEGER PRIMARY KEY,
        whale_id TEXT NOT NULL,
        part     TEXT,
        source   TEXT
      );
      CREATE INDEX IF NOT EXISTS idx_meta_whale ON orca_meta(whale_id);
    `);
  }

  /** Add one known crop to the catalogue. Returns its rowid. */
  enroll(entry: CatalogueEntry): number {
    const insertMeta = this.db.prepare(
      "INSERT INTO orca_meta(whale_id, part, source) VALUES (?, ?, ?)",
    );
    const insertVec = this.db.prepare(
      "INSERT INTO orca_vec(rowid, embedding) VALUES (?, ?)",
    );
    const tx = this.db.transaction((e: CatalogueEntry) => {
      const { lastInsertRowid } = insertMeta.run(e.whaleId, e.part, e.source ?? null);
      const rowid = Number(lastInsertRowid);
      insertVec.run(BigInt(rowid), toBlob(e.embedding));
      return rowid;
    });
    return tx(entry);
  }

  /** Bulk enroll, all in one transaction. */
  enrollMany(entries: CatalogueEntry[]): number {
    const tx = this.db.transaction((rows: CatalogueEntry[]) => {
      for (const r of rows) this.enroll(r);
      return rows.length;
    });
    return tx(entries);
  }

  /**
   * Find the individuals whose known crops are most similar to `embedding`.
   * Pulls the k nearest crops, then aggregates them per whale.
   */
  identify(embedding: number[] | Float32Array, k = 20): WhaleMatch[] {
    // The `k = ?` KNN constraint must sit directly on the vec0 table, so do the
    // search in a CTE and join the metadata afterwards.
    const rows = this.db
      .prepare(
        `WITH knn AS (
           SELECT rowid AS id, distance
           FROM orca_vec
           WHERE embedding MATCH ? AND k = ?
         )
         SELECT knn.id AS id, knn.distance AS distance, m.whale_id AS whaleId
         FROM knn JOIN orca_meta m ON m.id = knn.id
         ORDER BY knn.distance`,
      )
      .all(toBlob(embedding), k) as { id: number; distance: number; whaleId: string }[];

    const byWhale = new Map<string, number[]>();
    for (const r of rows) {
      const sim = 1 - r.distance; // cosine similarity
      const arr = byWhale.get(r.whaleId) ?? [];
      arr.push(sim);
      byWhale.set(r.whaleId, arr);
    }

    return [...byWhale.entries()]
      .map(([whaleId, sims]) => ({
        whaleId,
        bestSimilarity: Math.max(...sims),
        meanSimilarity: sims.reduce((a, b) => a + b, 0) / sims.length,
        votes: sims.length,
      }))
      .sort((a, b) => b.bestSimilarity - a.bestSimilarity);
  }

  stats(): { vectors: number; individuals: number } {
    const vectors = (this.db.prepare("SELECT COUNT(*) n FROM orca_meta").get() as { n: number }).n;
    const individuals = (
      this.db.prepare("SELECT COUNT(DISTINCT whale_id) n FROM orca_meta").get() as { n: number }
    ).n;
    return { vectors, individuals };
  }
}
