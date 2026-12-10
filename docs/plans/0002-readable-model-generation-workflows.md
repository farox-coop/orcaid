# Plan: Readable model generation workflows

- **Status:** Implemented — pending human review
- **Date:** 2026-12-10

## Problem

The root README gives a short app setup but does not explain how to create or try the models. `training/README.md` combines detector and embedder work into one long sequence. `public/models/README.md` has standalone export snippets that do not match the repository's current export script. The existing dummy-model, catalogue-demo, and optional Happywhale fixture commands are not presented together, and their purposes and write locations need clearer explanations.

## Intended result

Make the existing workflows easy to scan by user goal: run the app, train the detector, train the embedder, export models, or try a local demo. Document commands and expected input/output paths accurately using the existing code and tools. Keep this plan documentation-only: do not change application or training code, add generators, or alter CLI behavior.

## Scope and acceptance criteria

- [x] The root README becomes a concise entry point that links to app setup, model workflows, and the model artifact reference; it accurately explains that photos are processed in-browser while the optional local catalogue API receives embeddings.
- [x] `training/README.md` presents independent detector and embedder workflows with prerequisites, exact commands, expected inputs/outputs, and where the workflows meet, reflecting the current scripts.
- [x] `public/models/README.md` documents the repository's actual commands and input/output contracts instead of conflicting standalone export recipes.
- [x] The docs explain the existing dummy ONNX app path, the `npm run seed -- --demo` catalogue path, and the optional Happywhale fixture download without conflating their purposes.
- [x] Commands distinguish working directories and state when existing commands write to `public/models/`, `datasets/`, or `orca.db`.
- [x] The synthetic fixture is not described as a real-orca dataset or evidence of model quality; the Happywhale rights warning remains visible.
- [x] No application, training, export, or data-generation code changes are included in this plan.

## Expected files

| File | Reason for change |
| --- | --- |
| `README.md` | Rework the root guide into a short start page with goal-based links and local demo commands. |
| `training/README.md` | Clarify existing detector, embedder, export, and demo workflows without changing scripts. |
| `public/models/README.md` | Align model shape and export instructions with the actual scripts. |
| `docs/plans/README.md` | Keep the plan index scope description accurate. |

## Privacy, data, and artifact effects

This plan changes documentation only. Do not execute the commands while documenting them. The documented dummy ONNX and catalogue demo commands write generated models or synthetic embeddings when run; identify their output paths and effects. The Happywhale downloader retrieves real photos and remains subject to the no-license/no-redistribution warning in `docs/readiness-web-identificacion-orcas.md`.

## Out of scope

- Changing `export_onnx.py`, `make_dummy_models.py`, or any other application/training code or command-line behavior.
- Adding a synthetic dataset generator or changing generated data formats.
- Changing model architecture, training hyperparameters, or claiming model accuracy from synthetic data.
- Downloading real datasets, training models, exporting models, generating fixtures, or seeding the local catalogue as part of this documentation work.
- Redesigning application behavior or the catalogue API.

## Validation

- Compared documented commands and paths with `training/train_yolo.py`, `training/make_crops.py`, `training/train_embedder.py`, `training/export_onnx.py`, `training/make_dummy_models.py`, `server/seed.ts`, `server/server.ts`, and `scripts/download-happywhale-orca-smoke.mjs`; documented that the default detector run name does not match the crop script's fixed checkpoint path.
- Checked model input/output descriptions and detector class order against `src/yolo.ts`, `src/embedder.ts`, `src/main.ts`, and `training/data.yaml`.
- Reviewed privacy, generated-artifact writes, synthetic-data limitations, and the Happywhale rights warning against the project guidance.
- No build, tests, training, model export, fixture download, or catalogue seed was run; the plan calls for documentation review only.

## Implementation record

Files changed:

- `README.md` — made it a concise app and workflow entry point; documented browser-side photo processing and the local demo effects.
- `training/README.md` — separated detector, embedder, and export steps; corrected dataset paths and documented inputs, outputs, commands, local demos, and the detector checkpoint path mismatch.
- `public/models/README.md` — documented actual export commands, runtime contracts, and the synthetic detector class-count mismatch.
- `docs/plans/README.md` — updated plan 0002's status and scope in the index.
- `docs/plans/0002-readable-model-generation-workflows.md` — recorded completed criteria, files, and documentation review.

## Human review

- **Reviewed by:**
- **Date:**
- **Notes:**
