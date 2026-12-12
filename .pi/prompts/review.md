---
description: Independently review one Ordo ticket against its spec and pinned base
argument-hint: "<candidate and ticket brief>"
---
Read `AGENTS.md`, `docs/agents/workflow.md`, and the `code-review` skill at the pinned base (`git show <base>:.agents/skills/code-review/SKILL.md`). Act as the independent reviewer. Apply both axes of the skill in this session: report Standards and Spec separately, cite code and requirements, distinguish blocking findings from suggestions, and state verification gaps. Inspect the exact `base..candidate` diff in your detached checkout. The runner executes the provided acceptance commands independently; sanity-check that those commands actually cover the acceptance criteria. Use the worktree for inspection and checks, not for changes to tracked files. Do not fix, commit, push, merge, edit the log, or post to the tracker.

End your answer with exactly one of these lines:
- `VERDICT: PASS` only if both axes pass and the acceptance evidence is sufficient.
- `VERDICT: FAIL` for a reproducible defect or missing implementation.
- `VERDICT: BLOCKED` if evidence, environment, or spec is insufficient to decide.

Assignment: $@
