import express from "express";
import { OrcaCatalogue } from "./db.ts";

const PORT = Number(process.env.PORT ?? 8787);
const catalogue = new OrcaCatalogue(process.env.DB_PATH ?? "orca.db");

const app = express();
app.use(express.json({ limit: "4mb" })); // embeddings are ~1280 floats

// The web app sets COEP=require-corp (for the wasm threads), so cross-origin
// responses it fetches MUST advertise CORP, and we need permissive CORS.
app.use((_req, res, next) => {
  res.set("Access-Control-Allow-Origin", "*");
  res.set("Access-Control-Allow-Headers", "Content-Type");
  res.set("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
  res.set("Cross-Origin-Resource-Policy", "cross-origin");
  if (_req.method === "OPTIONS") return res.sendStatus(204);
  next();
});

app.get("/stats", (_req, res) => res.json(catalogue.stats()));

// Add a known crop to the catalogue.
app.post("/enroll", (req, res) => {
  const { whaleId, part, embedding, source } = req.body ?? {};
  if (!whaleId || !Array.isArray(embedding)) {
    return res.status(400).json({ error: "whaleId and embedding[] are required" });
  }
  try {
    const id = catalogue.enroll({ whaleId, part, embedding, source });
    res.json({ id, ...catalogue.stats() });
  } catch (e) {
    res.status(400).json({ error: (e as Error).message });
  }
});

// Identify an unknown crop: returns ranked candidate individuals.
app.post("/identify", (req, res) => {
  const { embedding, k } = req.body ?? {};
  if (!Array.isArray(embedding)) {
    return res.status(400).json({ error: "embedding[] is required" });
  }
  try {
    const matches = catalogue.identify(embedding, k ?? 20);
    res.json({ matches });
  } catch (e) {
    res.status(400).json({ error: (e as Error).message });
  }
});

app.listen(PORT, () => {
  console.log(`OrcaID catalogue API on http://localhost:${PORT}`);
  console.log("Catalogue:", catalogue.stats());
});
