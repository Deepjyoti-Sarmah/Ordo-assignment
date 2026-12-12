# Agent work log

The orchestrator appends one entry per dispatch, handoff, review, integration, blocker, or correction. Implementers and reviewers post their evidence on the issue or PR for the orchestrator to link. Add new entries at the end; leave existing entries intact. This log indexes claims and evidence; it does not certify them.

Entry format:

- **UTC · ticket · role · event** — base/candidate/integrated SHA as applicable; evidence or issue/PR link; outcome; next action or blocker. For a correction, reference the old entry and record the new result.

## Entries

- **2026-12-12 10:11 UTC · [#2](https://github.com/Deepjyoti-Sarmah/Ordo-assignment/issues/2) · orchestrator · dispatch** — Pinned `ba14ee5ce43e` for [spec #1](https://github.com/Deepjyoti-Sarmah/Ordo-assignment/issues/1). One unblocked ticket; local sample available. Next: independent checks and Standards/Spec review. No geometry result yet.

- **2026-12-12 10:18 UTC · orchestrator · tonight parallel dispatch** — At user request launched isolated Herdr worktrees from `ba14ee5`: viewer (`t80`, `viewer/`), RGB pairing (`t81`, sample RGB helper and tests), phone pilot (`t82`, `scripts/phone/` and `docs/capture/`), dataset handoff (`t83`, `dataset/` and `docs/submission/`). Existing [#2](https://github.com/Deepjyoti-Sarmah/Ordo-assignment/issues/2) runner is monitored in `t7t`, not duplicated. These are in-flight assignments, not verified output.

- **2026-12-12 10:23 UTC · orchestrator · verification follow-ups** — Four delivery candidates exist (`f65349a` viewer, `d089892` RGB, `72bfd9e` phone, `d4f83b5` package); none integrated. Sent bounded browser/manifest and large-cloud checks, real-sample pairing audit, synthetic SfM registration check, and dataset schema/loader compatibility check to their respective panes. For #2, attempt 1 (`f2686e7`) failed independent Standards and Spec review: CI regression, duplicated projection, unsupported wall windows, missing feature gate, and invalid-input/omission gaps; the real check returned `fail` despite exit zero. The runner started attempt 2 from the pinned base.

- **2026-12-12 10:28 UTC · orchestrator · delivery check-in** — Attempt 2 (`62cf042`) produced a 20,250,624-point uncoloured cloud; its real-sample report says `inconclusive` because the wall and feature windows lack independent support. Review pending; not accepted. Asked viewer to test a bounded path for the 606 MB ASCII file, RGB to add a no-image audit and safe output handling, and phone to stand by for real footage rather than rerun COLMAP. Dataset CLI and all eight schema/loader tests passed in the package worktree; fallback run sheet committed there at `37a3b16`. No pushes or integration.

- **2026-12-12 10:33 UTC · orchestrator · phone delivery frontier** — User requested continued implementation and parallel tickets while capturing phone footage. Started P01 (local CPU SfM runtime, `t86`, parent `72bfd9e`) and V01 (approved local evidence images, `t87`, parent `03e14ea`) in separate worktrees. Started detached independent reviews of RGB SHA `d793db2` (`t85`) and dataset SHA `37a3b16` (`t84`). Drafted metric check and revisit-change tickets locally pending approval; no videos present. #2 attempt 3 had no clean candidate; attempt 4 is active.

- **2026-12-12 10:38 UTC · orchestrator · candidate review and follow-ups** — Independent reviews rejected RGB `d793db2` (input errors, absent pairing/selection proof, unsafe optional output) and dataset `37a3b16` (validation/schema mismatches, incomplete path guards, fixture claim); requested bounded fixes in `t81` and `t83`. Phone `8846925` reported 6/6 synthetic registrations; independently reran three CLI guard tests (pass), requested a reproducible smoke and output privacy checks in `t86`. Viewer `baca847` independently passed typecheck/build; browser acceptance still missing, requested in `t87`. No user video present; no integration.
