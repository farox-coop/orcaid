# Plan: Repository-wide Codex harness

- **Status:** Implemented — pending human review
- **Date:** 2026-12-10

## Problem

The repository has useful app, training, and data-readiness documentation but no repository-wide Codex instructions or repeatable plan workflow. Local datasets, a SQLite catalogue, model checkpoints, and ONNX files also need explicit protection.

## Intended result

Give Codex one set of instructions for the whole app and training repository, recommend plans for non-trivial changes without requiring approval, preserve the existing privacy and data-rights constraints, and leave completed plans for human review.

## Scope and acceptance criteria

- [x] Root instructions direct Codex to relevant project documents and model contracts.
- [x] Plans are the default for non-trivial work, optional for small edits, and never an approval gate.
- [x] Local datasets, the catalogue database, training results, and ONNX files are protected from unrequested overwrites or publication.
- [x] App privacy behavior and the Happywhale fixture's licensing warning are included.
- [x] The root README links to the repository-wide instructions and plan workflow.
- [x] The earlier training-only harness is removed to avoid conflicting instructions.

## Expected files

| File | Reason for change |
| --- | --- |
| `AGENTS.md` | Add repository-wide Codex workflow, privacy, data, artifact, and command guidance. |
| `docs/plans/README.md` | Add the plan index, usage guidance, and review lifecycle. |
| `docs/plans/TEMPLATE.md` | Provide a reusable plan format. |
| `docs/plans/0001-repository-wide-codex-harness.md` | Record this setup and leave it pending human review. |
| `README.md` | Link the root project guide to the Codex workflow. |
| `training/AGENTS.md` | Remove the narrower instructions after installing the root instructions. |
| `training/DOCS/PLANS/*` | Remove the duplicate training-only plan workflow. |
| `training/README.md` | Remove the temporary training-only workflow link. |

## Privacy, data, and artifact effects

No dataset, database, checkpoint, training run, model, or build output is changed. Existing `docs/readiness-web-identificacion-orcas.md`, local datasets, and model files remain in place. The new instructions describe how to protect them in future work.

## Validation

Reviewed the root README, readiness notes, package scripts, model contract documentation, application code, and training scripts. `git diff --check -- README.md training/README.md` passed. No tests, training, downloads, database seeding, crop generation, or model exports were run.

## Implementation record

- `AGENTS.md`: added repository-wide workflow and safeguards.
- `docs/plans/README.md`: added plan guidance and index.
- `docs/plans/TEMPLATE.md`: added the reusable plan format.
- `docs/plans/0001-repository-wide-codex-harness.md`: recorded this setup and its review status.
- `README.md`: added links to the root instructions and plan index.
- `training/AGENTS.md` and `training/DOCS/PLANS/`: removed the temporary training-only harness.
- `training/README.md`: removed the temporary Codex link.
- Validation: `git diff --check -- README.md training/README.md` passed; the new documentation paths were reviewed. No tests or data/model operations were run.

## Human review

- **Reviewed by:**
- **Date:**
- **Notes:**

