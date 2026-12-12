# F01 fallback release runbook — preparation only

**Status:** preparation draft; not a release approval or execution receipt. Base inspected: `ba14ee5ce43e547da9de4759c42e24499bd01e1f`. The fallback ticket is not accepted. No viewer, loader, sample reconstruction, or release link is asserted to work. Do not present candidate functionality as available until the applicable blockers below are closed with evidence.

## Release decision and boundary

F01 proposes one honestly labelled Capture plus a separate synthetic browser demo. Choosing this fallback instead of the full target requires human approval. No claim of a second visit, change, ground truth, verified RGB, pose coverage, or metric quality follows from this runbook. Never commit raw capture media, credentials, or unredacted artifacts. Only approved, redacted assets and links may be presented.

## Clean-checkout reproducibility checklist

Use a disposable clean checkout at the exact candidate SHA, not a developer's dirty tree. Record the SHA and verify clean status. The repository at the preparation base contains the agent workflow and spec, but not the proposed viewer, loader, sample recipe, or release output. Therefore the commands below are **checks to run if those interfaces exist**; their existence and successful operation are unverified. Do not report a missing command as a pass.

- [ ] Pin and record checkout SHA; `git status --short` is empty.
- [ ] Record runtime/tool versions and dependency lockfile identity. Exact setup command is currently **blocked: no application dependency manifest/lockfile or viewer/loader setup is present at the base**.
- [ ] Confirm sample source, revision, checksum, access permission, and whether it is available locally. **Blocked: no F01 sample or recipe is present; do not fetch/access private media for this preparation.**
- [ ] Reproduce only the approved Capture path using its documented command, if supplied. Expected PLY/report paths, flags, and sample recipe are **blocked: no implemented loader/reconstruction command or fixture at base**. The geometry spec's proposed `python -m ordo reconstruct ...` is a spec contract, not evidence that the module exists.
- [ ] Run the generated fixture test, then loader tests, then viewer build/test and browser smoke test, each using commands documented by the eventual implementation. **Blocked: no F01 fixture, loader, viewer, or corresponding commands at base.**
- [ ] Verify generated artifacts are deterministic where promised; inspect report status, source IDs, units, alignment statement, and omissions. **Not run; no artifacts.**
- [ ] Inspect page labels and every outgoing link in a clean browser. **Not run; no release page or approved release links.**
- [ ] Scan staged files and screenshots for raw media, identifying details, secrets, and unintended metadata; obtain required human permission/redaction signoff below before sharing.

### Required reproduction commands (record exact argv and exit status)

No F01 reproduction command is presently available. Once implemented, transcribe the actual documented commands here—do not infer them from this checklist:

| Purpose | Exact command / argv | Result |
|---|---|---|
| Clean checkout and version capture | `git rev-parse HEAD`; `git status --short`; runtime version commands | Not run for a release candidate |
| Dependency setup | **Blocked: command not supplied** | Not run |
| Generated-fixture test | **Blocked: command not supplied** | Not run |
| Capture loader/reconstruction | **Blocked: command not supplied; do not assume `ordo` exists** | Not run |
| Viewer build and browser smoke | **Blocked: command not supplied** | Not run |
| Privacy/link review | Human checklist below; no automated command specified | Not run |

## Receipt fields

Create a receipt per exact candidate SHA. A blank or `not run` field is not a pass.

- Candidate SHA; base SHA; clean checkout path and clean-status result.
- Operator and UTC time; OS/platform; runtime/tool versions; dependency lock identity.
- Sample identifier/revision and checksum (never private media path or credentials); access/permission reference; fixture identifier.
- Exact commands as argument vectors, working directory, exit codes, and redacted logs/artifact hashes.
- Generated output paths and hashes; report status; units; alignment status; source/frame IDs and omissions as reported.
- Viewer URL/environment only if actually launched; browser/version; observed result; tested links and destinations.
- Explicit distinctions: Capture-derived evidence, synthetic-only behavior, and unrun/unavailable checks.
- Privacy scan result, redaction reviewer, permission approver, approval date/scope, and any excluded material.
- Blockers, deviations, reviewer, and release decision. No receipt alone substitutes for acceptance.

## 3–5 minute walkthrough storyboard (target ~4:00)

This is a script outline, not a claim that the viewer or artifacts exist. If the required interface is unavailable, record that as a blocker; do not stage a fake success.

| Time | Show / say | Guardrail |
|---|---|---|
| 0:00–0:35 | State the candidate SHA and purpose: one Capture fallback, separate synthetic workflow demo. | Say explicitly that it is not a second visit and does not establish change. |
| 0:35–1:20 | Show clean-checkout receipt: pinned SHA, tool versions, exact commands and statuses. | Distinguish actually executed commands from unavailable commands. |
| 1:20–2:10 | If reproducible Capture output exists, show approved redacted geometry and its report; state whether it is sparse/unscaled fragment or metric-source geometry. | State alignment status and evidence limits; no colour/pose/scale/ground-truth claims beyond report. If absent, show blocker, not a substitute. |
| 2:10–2:55 | Show synthetic browser workflow, clearly labelled synthetic, only if build and smoke checks passed. | Never blend synthetic objects/evidence with Capture-derived geometry. If unavailable, mark unrun. |
| 2:55–3:35 | Walk parts A–H gap table and receipt, naming unrun checks. | No implication that unchecked parts passed. |
| 3:35–4:00 | Show permission/redaction signoff and release decision state. | No share/publish absent named human approval and approved destinations. |

## Parts A–H gap table

The issue does not define A–H. The following is a **working mapping for release planning, not an authoritative ticket taxonomy**. Confirm the mapping with the human owner before treating it as acceptance criteria.

| Part | Check to identify/perform | State at preparation base | Evidence needed to close |
|---|---|---|---|
| A — scope and honest labels | One-Capture boundary; no second-visit/change claims | Defined by issue; no release presentation | Human choice of fallback; reviewed copy/labels |
| B — source and permission | Pinned source, checksum, permitted use | Blocked: no sample/recipe or permission evidence in checkout | Source revision/checksum and explicit approval |
| C — loader/reproduction | Clean-checkout fixture and documented Capture command | Blocked: loader/command/fixture absent | Successful exact command receipt and outputs |
| D — geometry evidence | Fragment or pinned metric-source geometry, alignment explicit | Blocked: no generated Capture output/report | Inspectable report/artifact and bounded claims |
| E — synthetic workflow | Separate synthetic browser demo | Blocked: viewer/demo absent | Build, test, and browser smoke evidence |
| F — gap/receipt documentation | Part checklist and reproducibility receipt | This draft supplies a provisional checklist/schema only | Confirm A–H mapping and fill actual results |
| G — privacy/redaction | Scan assets, metadata, logs, links; redact | Not run; no release assets inspected | Recorded scan plus reviewer signoff |
| H — release review | Walkthrough, approved links, final human decision | Blocked: no release candidate, links, or signoff | Recorded dry-run and explicit approval |

## Permission and redaction signoff (must be completed by humans)

Do not publish or distribute until all applicable rows are completed. This preparation did not access media or inspect release assets.

| Approval | Name/role | Scope / asset IDs (no private paths) | Date (UTC) | Decision / evidence reference |
|---|---|---|---|---|
| Source-use permission | **Pending** | Pending | — | No permission evidence available |
| Redaction/privacy review | **Pending** | Pending | — | No assets inspected |
| Link/destination approval | **Pending** | Pending | — | No release links supplied |
| Final fallback choice and release approval | **Pending** | F01 fallback vs full target | — | Human decision required by issue |

**Current disposition:** checks identified; no application or media dry-run performed. The only dry-run available from the inspected base is repository/document preparation and, if desired, the repository's existing test suite. That suite does not establish F01 viewer, loader, sample, or release readiness.
