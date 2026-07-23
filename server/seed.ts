/**
 * Bulk-ingest known-whale embeddings into the sqlite-vec catalogue.
 *
 * Normal use — read a JSONL file, one crop per line:
 *   {"whaleId":"T046","part":"dorsal-fin","embedding":[0.01, ...1280 floats...],"source":"img1.jpg"}
 *
 *   npm run seed -- catalogue.jsonl
 *
 * Demo use — insert random normalized vectors so you can exercise /identify
 * before you have real models:
 *
 *   npm run seed -- --demo
 */
import { readFileSync } from "node:fs";
import { OrcaCatalogue, EMBED_DIM, type CatalogueEntry } from "./db.ts";

const catalogue = new OrcaCatalogue(process.env.DB_PATH ?? "orca.db");
const arg = process.argv[2];

function randomUnitVector(dim: number): number[] {
  const v = Array.from({ length: dim }, () => Math.random() * 2 - 1);
  const norm = Math.sqrt(v.reduce((a, x) => a + x * x, 0)) || 1;
  return v.map((x) => x / norm);
}

if (arg === "--demo") {
  const parts = ["dorsal-fin", "saddle-patch"];
  const rows: CatalogueEntry[] = [];
  for (const whaleId of ["T046", "J027", "K025", "L041"]) {
    // A few near-duplicate crops per whale so identify() has something to vote on.
    const base = randomUnitVector(EMBED_DIM);
    for (let i = 0; i < 3; i++) {
      const jittered = base.map((x) => x + (Math.random() - 0.5) * 0.05);
      const norm = Math.sqrt(jittered.reduce((a, x) => a + x * x, 0));
      rows.push({
        whaleId,
        part: parts[i % parts.length],
        embedding: jittered.map((x) => x / norm),
        source: `demo_${i}.jpg`,
      });
    }
  }
  catalogue.enrollMany(rows);
  console.log(`Seeded demo data. Catalogue:`, catalogue.stats());
} else if (arg && !arg.startsWith("--")) {
  const lines = readFileSync(arg, "utf8").split("\n").filter((l) => l.trim());
  const rows: CatalogueEntry[] = lines.map((l) => JSON.parse(l));
  catalogue.enrollMany(rows);
  console.log(`Ingested ${rows.length} crops from ${arg}. Catalogue:`, catalogue.stats());
} else {
  console.error("Usage: npm run seed -- <catalogue.jsonl>   |   npm run seed -- --demo");
  process.exit(1);
}
