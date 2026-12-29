# Elephant-Goldfish review tracking

This directory records bounded reviews using Google's [Elephant-Goldfish Model](https://github.com/google/elephant-goldfish-model). The initial tool checkout is at `../../../.tools/elephant-goldfish-model` relative to this directory, outside the Git repository. Tool revision: `e9e1f06aa4e26e95cd4ed37210a0632202c429e9` (Apache-2.0). This is a local checkout workflow, not a registered Codex plugin installation.

The Elephant reads project state and maintains evidence. Fresh-context Goldfish reviewers read the source and the supplied documentation without the parent conversation. This initial review used `agents/codebase_details.md`, `resources/document_standards/re-implementation-standard.md` and Codex integration guidance. It is a bounded code/document review, not the complete multi-round specification approval workflow.

## Interface

- [Review findings](2026-11-08-code-review.md): source locations, scope, evidence and dispositions.
- [Task source](../../.agents/board/backlog/R008-egm-review.md): open repairs and completion criteria.
- [Current research status](../recovery/RECOVERY_PROGRESS.md): existing recovery evidence and limitations.

## Invariants

- Preserve historical results and the upstream baseline; record the reviewed commit.
- Keep reviewed findings separate from reproduced failures and repaired behavior.
- Do not download RadioML; retain the existing R004 scientific backlog.
- Use `fork_turns: "none"` for Goldfish reviewers. Instruction-file exclusion is unverified; fresh conversation context does not prove isolation from project instructions.

## Side effects

Reviews write reports and board/state updates. Tests may write temporary files and local outputs. No scheduled monitoring is configured. Functional fixes require separate recorded validation.

## Next review

Read repository `AGENTS.md`, memory state and the task source. Locate the complete EGM bundle or clone the pinned revision outside the source repository. Read `docs/codex.md` and the applicable skill/persona before dispatch. Give each fresh reviewer the target document, source reading list and standards. Record actual completion, failed reviewers, tests and unresolved findings; do not count launch as completion.
