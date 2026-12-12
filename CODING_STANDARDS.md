# Coding standards

**Scope:** New pipeline and viewer code. These standards do not select a viewer framework or require a retrofit of the bootstrap scripts.

## Module design

- **Keep the interface smaller than the problem it solves.** Give each rule one owner. A caller that reads a capture should not reconcile filenames, parse pose CSVs, or guess depth units. The capture module owns those rules and exposes validated frame records. It does not own reconstruction or the viewer.
- **Specify what callers must know.** At each public interface, document the relevant invariants, units and coordinate frames, ordering, failure behavior, and resource ownership. For large inputs, say whether the result streams, materializes, copies, or borrows data. Hide mechanics, not costs or assumptions.
- **Use the deletion test.** If removing a wrapper spreads a rule across callers, the wrapper earns its place. If removing it only removes a forwarding call, use the underlying module directly. Introduce an adapter interface only when there is a concrete substitution to support. Start with the module the current slice needs, not a plugin system.
- **Pass only what the receiver uses.** A viewer component that draws the path gets the path, not the entire scene or store. A geometry function takes the inputs needed for its operation, not a global settings object. Keep a cohesive typed record together when its fields share an invariant; don't flatten it into a dozen unrelated parameters.

## Types and ownership

- **Annotate named functions and methods.** Declare parameter and return types, including `None` or `void`. Declare types for records and values crossing module interfaces. Let the checker infer obvious local values and contextually typed inline callbacks. Write types that tell the reader something: use `FrameId`, `CameraIntrinsics`, or a small named record when the distinction prevents a real mix-up.
- **Keep `Any` / `any` out of authored contracts.** Treat dynamically shaped input (such as decoded JSON) as `object` (Python) or `unknown` (TypeScript), then validate and narrow at the seam. A cast is not validation. Contain weak library types in a small adapter; if an escape hatch is unavoidable, scope it to the exact line and explain why the value is safe there.
- **Make ambiguous arguments keyword-only in Python.** Use `*` for units-bearing options, tolerances, flags, and adjacent arguments that look interchangeable. Leave an obvious primary input positional. For example: `project_depth_to_world(observation, *, max_depth_m=6.0)` if depth clipping belongs to that operation's contract. Don't expose options a caller has no reason to change.
- **Use fixed-shape value records.** Prefer `@dataclass(frozen=True, slots=True)` for Python metadata and values that should not change after construction. `slots=True` prevents adding ordinary per-instance attributes on these records; `frozen=True` prevents ordinary field reassignment. Neither makes a contained list or NumPy array immutable. Use immutable field types where practical and give arrays an explicit ownership and mutation policy. In TypeScript, use `readonly` for caller-owned data that must not be mutated through that interface.
- **Make spatial conventions visible.** Prefer names such as `timestamp_ns`, `depth_m`, and `camera_to_world`. Declare axis conventions and transform direction at the geometry seam. Annotate array dtype where practical; validate shape, alignment, and any required finite values at ingestion because array annotations alone do not prove those invariants.

## State and effects

- **Use one owner for each piece of state.** Derive values from that owner instead of storing copies that can drift. Don't represent mutually exclusive modes with independent flags such as `isLoading`, `hasError`, and `isReady`. Use variant types that carry only the data valid in that state, such as `Loading(request_id)`, `Ready(scene)`, and `Failed(error)`.
- **Use a reducer where event order matters.** Express transitions as `next_state = reduce(state, event)`. Make the reducer pure and exhaustive over the event variants. Perform I/O, clocks, randomness, and UI effects outside it; pass their results back as typed events. Specify what happens for invalid, duplicate, and stale events when those are possible. For example, a scene-load completion may update the viewer only if its request ID matches the active load.
- **Don't model a linear calculation as a state machine.** A one-shot CLI can compose typed stage functions and return a result or fail. Add explicit stages and transitions when the spec calls for resume, retry, or asynchronous completion; define what evidence makes a persisted stage complete. Keep rendering-library objects and mutable computation buffers with their owners, not in reducer state.

## Names, comments, and failures

- **Name the behavior, not the mechanism.** `project_depth_to_world` tells a reader what changed; `process_data` does not. Match the name to the promised contract: a `validate_*` call should not silently repair input.
- **Comment on why.** Explain a calibration assumption, non-obvious transform order, tolerance rationale, or ownership constraint. Express what the code does in names and structure instead of narrating it line by line. Use a docstring when the caller needs information the types cannot express.
- **Make failure actionable.** Fail at the seam with the frame ID/path and violated invariant when available. Treat a skipped frame as a deliberate, observable policy, not a broad exception handler that quietly drops data. Catch errors where the caller can recover or add useful context.

## Verification

- Test through the same interface callers use. For geometry, cover a small independently calculable case and assert units and coordinates with a justified tolerance; use a real capture for an integration check. For a reducer, cover a valid path, a failure, and stale or invalid events the spec allows. Test outcomes, not private call sequences.
- Keep format, lint, and type checks repeatable in CI when the first code for each stack lands. Proposed defaults: Ruff and Pyright strict for Python; TypeScript strict and typed ESLint rules against explicit `any` and unsafe propagation if the viewer uses TypeScript. A passing type check does not replace review of units, ownership, interface depth, or transitions.
- In the Standards review, cite this file and the changed code for each violation. Review the changed slice; track unrelated cleanup separately.
