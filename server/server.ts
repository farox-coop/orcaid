import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { dirname, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import express from "express";
import { OrcaCatalogue } from "./db.ts";
import { parseRuntimeManifest, PART_LABELS, type PartLabel } from "../src/modelManifest.ts";

const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const manifestPath = resolve(repoRoot, "public/models/model-manifest.json");
const runtime = parseRuntimeManifest(JSON.parse(readFileSync(manifestPath, "utf8")) as unknown);

function sha256(bytes: Buffer): string {
  return createHash("sha256").update(bytes).digest("hex");
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

interface GalleryEvidence {
  vectorCountByPart: Record<PartLabel, number>;
  identityCountByPart: Record<PartLabel, number>;
}

function readGalleryEvidence(): GalleryEvidence {
  const modelRoot = resolve(repoRoot, "public/models");
  const galleryUrl = runtime.galleryManifest.url.slice("/models/".length);
  const galleryPath = resolve(modelRoot, galleryUrl);
  if (galleryPath !== modelRoot && !galleryPath.startsWith(modelRoot + sep)) {
    throw new Error("Gallery manifest path must stay under public/models.");
  }
  const bytes = readFileSync(galleryPath);
  if (sha256(bytes) !== runtime.galleryManifest.sha256) {
    throw new Error("Gallery manifest hash does not match the runtime manifest.");
  }
  const gallery = JSON.parse(bytes.toString("utf8")) as unknown;
  if (
    !isRecord(gallery) || gallery.schemaVersion !== 1 ||
    gallery.revision !== runtime.galleryRevision ||
    gallery.preprocessingRevision !== runtime.embedder.preprocessingRevision ||
    !isRecord(gallery.embedderRevisionByPart) ||
    !isRecord(gallery.vectorCountByPart) ||
    !isRecord(gallery.identityCountByPart)
  ) {
    throw new Error("Gallery metadata does not match the selected runtime revision.");
  }
  const embedderRevisionByPart = gallery.embedderRevisionByPart as Record<string, unknown>;
  const vectorCounts = gallery.vectorCountByPart as Record<string, unknown>;
  const identityCounts = gallery.identityCountByPart as Record<string, unknown>;
  const vectorCountByPart = {} as Record<PartLabel, number>;
  const identityCountByPart = {} as Record<PartLabel, number>;
  for (const part of PART_LABELS) {
    const vectorCount = vectorCounts[part];
    const identityCount = identityCounts[part];
    if (
      embedderRevisionByPart[part] !== runtime.galleryManifest.embedderRevisionByPart[part] ||
      typeof vectorCount !== "number" || !Number.isInteger(vectorCount) || vectorCount < 0 ||
      typeof identityCount !== "number" || !Number.isInteger(identityCount) || identityCount < 0
    ) {
      throw new Error(`Gallery metadata is invalid for ${part}.`);
    }
    vectorCountByPart[part] = vectorCount;
    identityCountByPart[part] = identityCount;
  }
  return { vectorCountByPart, identityCountByPart };
}

const gallery = readGalleryEvidence();
const databasePath = resolve(repoRoot, "datasets/orca_identity/orcaid-pilot-catalogue-v2.sqlite");
const catalogue = new OrcaCatalogue(databasePath);
const databaseCounts = catalogue.compatibleStats(
  runtime.galleryManifest.embedderRevisionByPart,
  runtime.galleryRevision,
);
for (const part of PART_LABELS) {
  if (
    databaseCounts[part].vectors !== gallery.vectorCountByPart[part] ||
    databaseCounts[part].individuals !== gallery.identityCountByPart[part]
  ) {
    catalogue.close();
    throw new Error(`Local catalogue does not match the gallery counts for ${part}.`);
  }
}

const app = express();
app.use(express.json({ limit: "128kb" }));
app.use((request, response, next) => {
  const origin = request.headers.origin;
  if (origin === "http://127.0.0.1:5173" || origin === "http://localhost:5173") {
    response.setHeader("Access-Control-Allow-Origin", origin);
    response.setHeader("Vary", "Origin");
  }
  response.setHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
  response.setHeader("Access-Control-Allow-Headers", "Content-Type");
  if (request.method === "OPTIONS") return response.sendStatus(204);
  next();
});

app.get("/health", (_request, response) => {
  response.json({ mode: "pilot", galleryRevision: runtime.galleryRevision });
});

app.post("/identify", (request, response) => {
  const body = request.body as unknown;
  if (!isRecord(body)) return response.status(400).json({ error: "Expected a JSON object." });

  const part = body.part;
  if (typeof part !== "string" || !PART_LABELS.includes(part as PartLabel)) {
    return response.status(400).json({ error: "Specify a valid orca part." });
  }
  const embedderRevision = runtime.galleryManifest.embedderRevisionByPart[part as PartLabel];
  if (body.embedderRevision !== embedderRevision || body.galleryRevision !== runtime.galleryRevision) {
    return response.status(409).json({ error: "The embedding and gallery revisions must match." });
  }
  if (
    !Array.isArray(body.embedding) || body.embedding.length !== 1280 ||
    body.embedding.some((value) => typeof value !== "number" || !Number.isFinite(value))
  ) {
    return response.status(400).json({ error: "The embedding must contain 1280 finite values." });
  }

  try {
    const matches = catalogue.identify(body.embedding as number[], {
      part: part as PartLabel,
      embedderRevision,
      galleryRevision: runtime.galleryRevision,
    });
    return response.json({ mode: "pilot", matches });
  } catch (error) {
    return response.status(400).json({ error: (error as Error).message });
  }
});

const port = Number(process.env.PORT ?? 8787);
const server = app.listen(port, "127.0.0.1", () => {
  console.log(`OrcaID PoC API ready at http://127.0.0.1:${port}`);
});
server.on("close", () => catalogue.close());
