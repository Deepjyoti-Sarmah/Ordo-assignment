# First reconstruction: decisions so far

- **First proof:** Use the existing Stray Scanner sample to reconstruct a small, uncoloured point cloud in metres from depth, intrinsics, and recorded camera poses. Provide a numeric alignment report and one command that regenerates both artifacts. Verify RGB pairing separately before adding colour.
- **Review baseline:** Use the approved [coding standards](../../CODING_STANDARDS.md) for new pipeline code. Pin the version in Git before dispatching the first ticket.
- **Input failures:** Stop on a missing or malformed required frame record and identify the frame, file, and violated rule. Omit individual pixels that lack a usable depth measurement and report how many were omitted.
- **Evidence:** Test projection against hand-calculated coordinates, including a nontrivial camera rotation and translation. On the real sample, compare held-out views against a reference wall and check a shared static feature that can reveal errors along the wall. Use recorded poses without re-aligning the views. Report insufficient real evidence as inconclusive, not as a pass.
- **Capture plan:** No LiDAR device is available, but phone video can be recorded for the final walks. Use the existing sample for development; it has only one capture and no independent tape measurements. Plan the phone workflow separately from the first reconstruction ticket.
