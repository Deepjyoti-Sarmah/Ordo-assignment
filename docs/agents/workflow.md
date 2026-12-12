# Agent workflow

| Role | Owns | Produces |
|---|---|---|
| Orchestrator (GPT-6.2 Sol / medium) | Spec, ready frontier, review receipts, integration | Verified changes on a spec integration branch |
| Implementer (GPT-6 Luna / low) | One ticket in one branch and worktree | A candidate commit and its acceptance evidence |
| Reviewer (GPT-6.2 Sol / medium) | Independent, detached checkout of the candidate | Standards and Spec findings; verdict for the exact SHA |

The orchestrator does not implement tickets. The reviewer does not patch candidates. The orchestrator may integrate verified work into the spec branch without asking for each ticket. Only a human approves the final PR to `main`.

## 1. Spec → tickets

1. Agree on the design. Run `/skill:to-spec` to publish an approved spec with acceptance and testing decisions. Use a repository commit or a pinned issue revision/comment as the spec reference.
2. Draft vertical slices using `/to-ticket` or `/skill:to-tickets`. Each ticket specifies blockers, observable acceptance criteria, and how to verify them. Get approval of the graph before publishing to GitHub Issues. Apply `ready-for-agent` to approved tickets.
3. Start a spec integration branch from `main`. Use `/implement-spec` to coordinate the graph using this runner. The upstream `/skill:implement-spec` also defines the decomposition; this repo supplies its own dispatch and verification mechanism.

## 2. Dispatch the ready frontier

Run only approved tickets whose blockers are integrated. Parallelise independent slices; sequence tickets that would edit the same contract. Do not dispatch the same ticket twice concurrently. Put one JSON manifest per ticket under `.orchestration/` (ignored):

```json
{
  "id": "123-frame-loader",
  "issue": "https://github.com/Deepjyoti-Sarmah/Ordo-assignment/issues/123",
  "spec": "docs/specs/capture.md at <commit SHA>",
  "brief": "Implement the agreed frame loader. Acceptance: all frame records preserve their source IDs.",
  "checks": [["python3", "-m", "unittest", "discover", "-s", "tests", "-v"]]
}
```

The manifest above is illustrative; choose acceptance commands that exercise the actual ticket. `checks` is an array of argument vectors, not shell fragments. The orchestrator approves those commands and any fixture paths. Workers share your OS account and are **not sandboxed**; a worktree isolates Git edits, not credentials or processes. Never dispatch arbitrary public issue text or run externally supplied commands unattended. Do not assume that raw inputs are available in a fresh worktree.

```bash
python3 scripts/agents.py run --base integration/capture --jobs 2 \
  .orchestration/123.json .orchestration/124.json
```

The runner pins the base once per batch, opens a fresh Pi process and worktree per attempt, and calls `/implementation`. The worker follows `tdd` and commits only the assigned slice. The runner independently executes the checks in a detached candidate checkout, then calls `/review`, which applies the Standards and Spec axes of `code-review`. An `approved` receipt requires a real clean commit, green independent checks, and a matching review verdict. Missing, invalid, or inconclusive review is `blocked`, never a pass.

### Retry and escalation

A rejected implementation starts over from the pinned base in a new worktree/context, using only the ticket and the last failure reference. Attempts 1–3 use Luna/low. The fourth attempt uses Sol/medium. If that fails, stop and ask the orchestrator to diagnose the spec or split the ticket; do not retry indefinitely. A missing tool, timeout, Pi process error, or inconclusive review stops as `blocked` instead of burning implementation retries.

Receipts and logs live under `.orchestration/runs/` and stay local. The runner never pushes, merges, closes issues, or edits the work log. Worktrees are retained for inspection; remove them with `git worktree remove <path>` after preserving any needed evidence. Do not publish discarded attempts or raw transcripts.

## 3. Verify → integrate → publish

1. For each approved receipt, read the candidate SHA, pinned base, independent check outputs, and review. Reconfirm that the issue is ready and the reviewed candidate is what you will merge. Publish only a redacted summary of the commands, exit codes, verdict, and SHA. Mark unrun work as `not run`.
2. Integrate candidates one at a time into the spec branch. If it advanced while the ticket ran, inspect overlap and reverify the combined result. For conflicts or material overlap, have a fresh implementer reconcile the candidate and get it reviewed again before merging. Never replace a reviewed SHA with a different candidate silently.
3. Append the integration receipt to the [work log](WORK_LOG.md) and push the spec branch. Open a PR to `main`, with ticket references and acceptance evidence. Do not close tickets merely because the spec branch contains the code; use closing references in the final PR if appropriate. Do not merge that PR automatically.

## 4. Log and resume

Implementers and reviewers return handoffs; the orchestrator is the sole writer to the Markdown log. Append receipts; correct mistakes with new entries referencing the old ones. CI checks that existing bytes are preserved on PRs to `main`. The log indexes evidence; it is not evidence by itself.

Pi compacts automatically after it measures more than roughly 150,000 context tokens for either configured model. This is a trigger, not a cap. At milestones, persist the ticket, spec, HEAD, worktree, last check, and next action so resuming does not depend on the model summary. On resume, re-check Git and issue state.

## Skill provenance

The vendored `to-spec`, `to-tickets`, `implement-spec`, `tdd`, and `code-review` skills are from [mattpocock/skills at `5bcbab`](https://github.com/mattpocock/skills/tree/5bcbabacf49c8158152a05ce361e0b5b846dd888), under the included [MIT license](MATTPocock-SKILLS-LICENSE.txt).
