---
description: Orchestrate an approved spec and its GitHub ticket graph
argument-hint: "<spec reference>"
---
Read `docs/agents/workflow.md` and `.agents/skills/implement-spec/SKILL.md`. Use the repo workflow when it specifies a different dispatch, review, or integration mechanism. Confirm the spec and approved issue dependencies. Start a spec integration branch, record the ready frontier, and dispatch independent tickets with `python3 scripts/agents.py run` using local manifests as documented. Inspect the receipts and rerun checks on the integrated tip before recording a ticket as integrated. Stop for a human at the final merge to `main`. Do not write project implementation yourself.

Spec: $@
