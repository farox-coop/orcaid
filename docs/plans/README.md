# Codex work plans

Plans live in `docs/plans/`. They help keep non-trivial work scoped and reviewable; they do not require approval before implementation.

## When to make a plan

Use a plan by default when a change affects multiple files, product behavior, APIs, model training, dataset layout, model inputs or outputs, or another project boundary. Skip a plan for small, localized edits. If the choice is not obvious, briefly explain why the work proceeds with or without a plan.

For product and data-readiness work, read [`../readiness-web-identificacion-orcas.md`](../readiness-web-identificacion-orcas.md) as context. Keep that existing document in place; it is project guidance, not a plan-status index.

## Plan contents

Use [`TEMPLATE.md`](TEMPLATE.md) as a starting point. A plan states the problem and intended result, acceptance criteria, expected files and why they may change, validation steps, and any privacy, data, or artifact effects. Keep its scope and file map current during implementation.

## Status and review

- `Proposed — guidance`: proposed scope; implementation may proceed without approval.
- `In progress`: work is underway.
- `Implemented — pending human review`: implementation and validation notes are recorded; a person still needs to review the result.
- `Reviewed`: a person has reviewed the result.

Codex may set the first three statuses. Only a person may mark a plan `Reviewed`. Plans are records and do not block implementation while awaiting review.

## Plans

| Plan | Status | Scope |
| --- | --- | --- |
| [0001 — Repository-wide Codex harness](0001-repository-wide-codex-harness.md) | Implemented — pending human review | Add root instructions and a lightweight plan workflow for the app, data, and model-training code. |
| [0002 — Readable model generation workflows](0002-readable-model-generation-workflows.md) | Implemented — pending human review | Clarify app setup, detector and embedder training, ONNX export, and local demo workflows in documentation. |
