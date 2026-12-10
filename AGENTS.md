# Codex instructions

These instructions apply to the whole repository.

## Before changing files

1. Read the root `README.md` and the documentation relevant to the task. For product direction and data readiness, consult `docs/readiness-web-identificacion-orcas.md`; for model training, read `training/README.md` and `training/data.yaml`.
2. Check `docs/plans/README.md` and any applicable plan before non-trivial work.
3. Follow existing boundaries and contracts. In particular, detector class names and order must match `training/data.yaml` and `src/main.ts`; ONNX input/output shapes are documented in `public/models/README.md`. Inspect the producer and consumer when changing a model or API contract.

## Plans

- Use a plan by default for non-trivial work, especially changes spanning files or affecting product behavior, model training, data formats, APIs, or model inputs and outputs.
- Small, localized changes such as a typo fix or a narrow documentation correction do not need a plan. Briefly explain when a plan is skipped if the reason is not obvious.
- Plans are a working aid, not an approval gate. Codex may proceed without waiting for a person to approve a plan.
- Keep the plan's scope, file map, and validation steps current as the work changes. After implementation, record the files changed, the reason for each change, and the validation performed. Leave completed plans marked `Implemented — pending human review`; only a person may mark them `Reviewed`.
- Do not create commits or pushes automatically.

## Privacy, data, and artifacts

- Preserve the documented privacy behavior: uploaded whale photos are processed in the browser and are not sent to the catalogue API or third-party services. Ask before adding image upload, remote inference, analytics, or another data-sharing path.
- Treat datasets, labels, local databases, checkpoints, training runs, model files, and other generated outputs as user data. Do not delete or overwrite them unless the user explicitly authorizes that exact operation. If an operation may overwrite an existing artifact and the request does not make that clear, ask first.
- The repository's `.gitignore` excludes local datasets, SQLite files, ONNX files, and some training outputs. Do not add these files to Git or change ignore rules to expose them without the user's explicit request.
- `docs/readiness-web-identificacion-orcas.md` says the local Happywhale smoke photos have no declared license and must not be published or redistributed. Confirm rights before using that set for training, a public demo, upload, or redistribution. Run `scripts/download-happywhale-orca-smoke.mjs` only when the user asks to download or regenerate the local fixture.
- Inspect side effects before running a script. `npm run seed` writes to the local SQLite catalogue; model training, crop generation, and ONNX export write files. Preserve existing database and model artifacts.

Important data and artifact paths include:

- `datasets/` — local datasets and downloaded smoke photos; ignored by Git.
- `orca.db` and its SQLite companion files — local catalogue state; ignored by Git.
- `training/runs/`, `training/efficientnet-b0-embed.pt`, and training checkpoints.
- `public/models/*.onnx` — runtime models; ignored by Git.
- `dist/` — generated web build output; ignored by Git.

## Running commands

- Brief, relevant validation may be run when useful. `npm run build` is the documented application build check. Do not add or run tests unless the user asks to test or verify the implementation.
- Do not start model training, generate crops, export real or dummy models, download datasets, seed or reset the catalogue, or run a multi-stage pipeline unless the user explicitly asks for that operation.
- Run only the operations the user requested. Explain important writes or external network access before execution when they are not clear from the request.

