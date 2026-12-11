---
status: accepted
date: 2026-12-11
---

# A null is an answer where the prompt and the model agree

Decided in the release after 2.16.0. Builds on the `schema_complete` grader and
`PackManifest.nullable`.

## Context and problem statement

`schema_complete` fails a reply whose fields are empty. Two things say where an empty field is an
answer. The prompt pack lists the paths its prompt asks for null on (`PackManifest.nullable`). The
output model says which fields admit None at all (`nullable_paths`).

Neither is enough alone. The model types many fields nullable that the prompt never offers null
for, and exempting all of them stops the grader measuring anything. The list is hand-kept, and a
path stays on it after the model stops typing that field nullable. A consumer therefore
intersected the two by hand.

## Decision

**`call.graders.declared_nulls(listed, model)`** returns the listed paths that
`nullable_paths(model)` also holds. With no model, or nothing listed, it returns the empty set.

## Consequences

- A stale path on a manifest exempts nothing.
- Loading the pack and resolving its model stay with the caller, and so does what a pack that
  does not load means. `schema_complete_by_pack` takes the caller's lookup unchanged.

## Alternatives considered

- **`schema_complete_by_pack` resolves the model itself.** Rejected: `call` would import
  `prompts` to load a pack, and the consumer's import roots would have to pass through a grader.
