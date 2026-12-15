export const PART_LABELS = [
  "aleta-dorsal",
  "mancha-de-silla",
  "mancha-ocular",
] as const;

export type PartLabel = (typeof PART_LABELS)[number];

export interface ModelArtifact {
  url: string;
  revision: string;
  sha256: string;
}

export interface RuntimeManifest {
  schemaVersion: 1;
  mode: "pilot";
  detector: {
    model: ModelArtifact;
    classLabels: PartLabel[];
    inputSize: number;
    nmsIouThreshold: number;
    scoreThresholdByPart: Record<PartLabel, number>;
  };
  embedder: {
    kind: "shared";
    model: ModelArtifact;
    outputDimension: 1280;
    preprocessingRevision: "letterbox-meanpad-v1";
  };
  galleryRevision: string;
  galleryManifest: {
    revision: string;
    url: string;
    sha256: string;
    preprocessingRevision: "letterbox-meanpad-v1";
    embedderRevisionByPart: Record<PartLabel, string>;
  };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function parseModel(value: unknown, name: string): ModelArtifact {
  if (!isRecord(value)) throw new Error(`${name} must be an object.`);
  const { url, revision, sha256 } = value;
  if (
    typeof url !== "string" || !url.startsWith("/models/") ||
    typeof revision !== "string" || !revision ||
    typeof sha256 !== "string" || !/^[a-f0-9]{64}$/.test(sha256)
  ) {
    throw new Error(`${name} needs a local model URL, revision, and SHA-256.`);
  }
  return { url, revision, sha256 };
}

function parseUnitInterval(value: unknown, name: string): number {
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0 || value > 1) {
    throw new Error(`${name} must be between 0 and 1.`);
  }
  return value;
}

export function parseRuntimeManifest(value: unknown): RuntimeManifest {
  if (!isRecord(value) || value.schemaVersion !== 1 || value.mode !== "pilot") {
    throw new Error("The runtime manifest must select PoC pilot mode.");
  }
  const detector = value.detector;
  const embedder = value.embedder;
  const gallery = value.galleryManifest;
  if (!isRecord(detector) || !isRecord(embedder) || !isRecord(gallery)) {
    throw new Error("The runtime manifest is missing detector, embedder, or gallery settings.");
  }

  if (
    !Array.isArray(detector.classLabels) || detector.classLabels.length !== PART_LABELS.length ||
    detector.classLabels.some((label, index) => label !== PART_LABELS[index])
  ) {
    throw new Error("Detector class names and order must match training/data.yaml.");
  }
  if (
    typeof detector.inputSize !== "number" ||
    !Number.isInteger(detector.inputSize) || detector.inputSize < 1
  ) {
    throw new Error("Detector inputSize must be a positive integer.");
  }
  if (!isRecord(detector.scoreThresholdByPart)) {
    throw new Error("The detector needs one score threshold for each part.");
  }
  const scoreThresholdByPart = {} as Record<PartLabel, number>;
  for (const part of PART_LABELS) {
    scoreThresholdByPart[part] = parseUnitInterval(
      detector.scoreThresholdByPart[part],
      `scoreThresholdByPart.${part}`,
    );
  }
  const nmsIouThreshold = parseUnitInterval(detector.nmsIouThreshold, "nmsIouThreshold");

  if (
    embedder.kind !== "shared" || embedder.outputDimension !== 1280 ||
    embedder.preprocessingRevision !== "letterbox-meanpad-v1"
  ) {
    throw new Error("The PoC requires the shared 1280-d letterbox-meanpad-v1 embedder.");
  }
  const embedderModel = parseModel(embedder.model, "embedder.model");
  const galleryRevision = value.galleryRevision;
  if (
    typeof galleryRevision !== "string" || !galleryRevision ||
    gallery.revision !== galleryRevision ||
    gallery.preprocessingRevision !== embedder.preprocessingRevision ||
    typeof gallery.url !== "string" || !gallery.url.startsWith("/models/") ||
    typeof gallery.sha256 !== "string" || !/^[a-f0-9]{64}$/.test(gallery.sha256) ||
    !isRecord(gallery.embedderRevisionByPart)
  ) {
    throw new Error("Gallery revision and embedder metadata are incompatible.");
  }
  const revision = `${embedderModel.revision}:${embedderModel.sha256}@${embedder.preprocessingRevision}`;
  const embedderRevisionByPart = {} as Record<PartLabel, string>;
  for (const part of PART_LABELS) {
    if (gallery.embedderRevisionByPart[part] !== revision) {
      throw new Error(`Gallery uses an incompatible embedder for ${part}.`);
    }
    embedderRevisionByPart[part] = revision;
  }

  return {
    schemaVersion: 1,
    mode: "pilot",
    detector: {
      model: parseModel(detector.model, "detector.model"),
      classLabels: [...PART_LABELS],
      inputSize: detector.inputSize,
      nmsIouThreshold,
      scoreThresholdByPart,
    },
    embedder: {
      kind: "shared",
      model: embedderModel,
      outputDimension: 1280,
      preprocessingRevision: "letterbox-meanpad-v1",
    },
    galleryRevision,
    galleryManifest: {
      revision: galleryRevision,
      url: gallery.url,
      sha256: gallery.sha256,
      preprocessingRevision: "letterbox-meanpad-v1",
      embedderRevisionByPart,
    },
  };
}

let manifestPromise: Promise<RuntimeManifest> | undefined;

export function loadRuntimeManifest(): Promise<RuntimeManifest> {
  if (!manifestPromise) {
    const url = import.meta.env.VITE_MODEL_MANIFEST ?? "/models/model-manifest.json";
    manifestPromise = fetch(url)
      .then((response) => {
        if (!response.ok) throw new Error(`Could not load runtime manifest (${response.status}).`);
        return response.json() as Promise<unknown>;
      })
      .then(parseRuntimeManifest)
      .catch((error) => {
        manifestPromise = undefined;
        throw error;
      });
  }
  return manifestPromise;
}

export function embedderIdentityForPart(manifest: RuntimeManifest, _part: PartLabel): string {
  const model = manifest.embedder.model;
  return `${model.revision}:${model.sha256}@${manifest.embedder.preprocessingRevision}`;
}
