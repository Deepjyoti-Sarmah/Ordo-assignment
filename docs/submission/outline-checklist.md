# Submission write-up outline and release checklist

**Draft scaffold, not a report of completed work.** Replace prompts with verified evidence; omit or mark unavailable anything not run. Keep the final narrative to two pages maximum, excluding appendices/artifacts.

## Write-up outline (≤2 pages)

1. **Problem and deliverable:** two walks, requested spatial map, object inventory, and change comparison. State which deliverables exist and which do not.
2. **Data and method:** source/provenance and authorization; capture coverage; coordinate convention, units, calibration/pose inputs; reconstruction and object/change methods. Separate measured source scale from independent validation.
3. **Evidence and results:** cite artifact paths and source frame IDs; report only measured values and uncertainty with method. Explicitly say “not evaluated” where absent. No invented objects, changes, metrics, or measurements.
4. **Limitations and privacy:** missing frames/evidence, alignment/scale confidence, redaction and release limits; planned follow-up.

## Recording beats (3–5 minutes)

- 0:00–0:30 — State the task, dataset status, and what is sample versus final.
- 0:30–1:15 — Show provenance, capture coverage, and privacy-safe inputs.
- 1:15–2:15 — Demonstrate method/coordinate convention and a verifiable result; distinguish metric source from independent validation.
- 2:15–3:15 — Show map and evidence-linked object/change claims, or explicitly show unavailable sections.
- 3:15–4:00 — Run/refer to checks, note limitations, close with release status. Keep total runtime 3–5 minutes.

## Assignment evidence matrix

| Assignment claim | Evidence required | Current status |
|---|---|---|
| Two-walk spatial map | Versioned manifest, viewer/local assets, documented units/axes and coverage | Not supplied; synthetic example only |
| Metric scale | Source/calibration and an independent scale check with method/result | Scale checks unavailable/not run; no metric claim |
| Object inventory | IDs, labels, positions, per-object frame evidence and redacted assets | No objects claimed |
| Change between visits | Matched revisit evidence across both visits, method and uncertainty | Revisit evidence unavailable/not provided; not evaluated |
| Reproducibility | Command, dependencies, schema/loader and viewer verification | Loader CLI/tests provided; viewer compatibility not run |
| Privacy | Authorization, redaction review, path/metadata review, no raw-media publication | Final release gate not run; no media committed |

## Final release checklist (do not check without evidence)

- [ ] Mark every artifact **sample/final** and **synthetic/real**; identify metric source and independent validation separately.
- [ ] Verify provenance/authorization and checksums; do not publish raw captures or credentials.
- [ ] Run independent scale checks and acquire revisit evidence; both are currently unavailable/not run and must remain marked so until evidenced.
- [ ] Confirm coordinate frame, units, pose/calibration conventions, and uncertainty are documented.
- [ ] Every object/change assertion has source frame IDs and required evidence; explicit unavailable results are retained.
- [ ] Run schema, stdlib loader/CLI tests, and actual viewer load; inspect relative assets for missing files and traversal.
- [ ] Complete redaction/privacy review of image, video, text, EXIF, and generated outputs.
- [ ] Verify all reported work was actually run; capture command, exit status, and artifact references.
- [ ] Recording is 3–5 minutes; write-up is at most two pages; no unsupported claims.
