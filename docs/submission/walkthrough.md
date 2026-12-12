# Screen recording script (target 4.5 minutes)

Before recording: start the viewer (`cd viewer && npm run dev`) and have these ready:
- the supermarket joint cloud and scene (`.orchestration/ordo-run/joint/cloud.ply`, `scene.json`)
- the mono cloud, inventory and blurred frames (`.orchestration/ordo-run/mono/cloud.ply`, `.orchestration/objects-v2/mono/inventory.json` and every file in `.orchestration/objects-v2/mono/frames/`)
- the write-up, the README and the Bonn `change_report.md`

Show only blurred outputs. Never show raw footage with people in it. Rehearse the viewer file picks once before recording.

## 0:00–0:20 · What this is

> "This pipeline turns walks from a worn camera into a coloured 3D map, a top-down plan, an object list linked to blurred source frames, and a report of what changed between two walks. Every stage writes its own measurements and says when it fails."

Show: the README's command table.

## 0:20–1:20 · Ordo's supermarket (Part A)

Show: the viewer with the joint cloud and `scene.json`. Press Top-down, then orbit once.

> "These are Ordo's three walks: mono, global-shutter stereo and rolling-shutter stereo, all fisheye with no calibration. One joint COLMAP model registered all 2,173 frames at 1.2 pixels of reprojection error, so all three walks are in one frame. The yellow lines are the three paths. The dense points come from stereo, with people masked out."

> "What it doesn't have is scale. Without the stereo baseline these are arbitrary units, so I can't measure anything in this store yet. With the baseline the command rescales it in about 17 minutes."

## 1:20–1:50 · Global vs rolling shutter (hardware)

Show: hardware point 3 in the write-up.

> "Because both stereo pairs are in the same map, I can compare them directly. Both register every frame, but the rolling-shutter pair is worse everywhere: 1.7 against 1.2 pixels of error, ten times the rotation scatter, five times worse row alignment, and a third of the dense points. Track with the global-shutter pair."

## 1:50–2:30 · Accuracy (Part C)

Show: the distance table in `docs/validation/bonn-distances.md`.

> "I couldn't tape-measure Ordo's store, so I measured against a laser scan of a public dataset. One walk passes with 1.7 cm median error; the other fails at 3.1. I picked walls, corners and desk tops from the laser first, then measured the maps: wall to wall over 5.3 m is 2 cm short, corner to corner 7.6 cm short, and the shorter distances are within 1 to 4 cm. My first corner fit said 14 cm, so corners are only good to about 6 cm."

> "For drift I tracked the same Bonn walk from video and depth alone and compared with motion capture. Where the camera really comes back within 30 cm of its start, the estimate is 1.5 m off: open-loop odometry accumulates every small error. That is why the device needs an IMU and the cloud needs loop closure."

## 2:30–3:20 · Objects (Part E)

Show: the viewer with the mono cloud, its `objects-v2` `inventory.json` and its `frames/`. Click a shelf run, a shopping basket and the fire extinguisher so their blurred evidence frames appear.

> "Each detection is placed in 3D through the map's poses, then merged across frames, and shelf sections that touch in a straight line become one shelf run. On the mono walk that gives 38 confident objects in 6 classes: shelf runs, baskets, a cart, fridges, a fire extinguisher. Below that confidence there are about 80 weak beverage detections I haven't checked. Each object links back to the frames that saw it, with people blurred before anything is saved."

## 3:20–4:10 · Change (Part F)

Show: `change_report.md` for Bonn and one late Bonn frame with only the box on the floor. Don't show the contact sheet: the person's face is unblurred in it.

> "On Bonn, someone carries in a box and leaves it. The person is marked transient and the box shows up in the right place, but at 54 voxels against a noise level of 57 the report doesn't claim it."

> "On Ordo's walks change detection didn't work, and I say so. The point clouds differ twenty-fold in density, so the diff mostly shows density. Object matching calls every shelf section 'moved', because each walk slices the shelving differently. I claim no change in the store."

## 4:10–4:30 · What I'd change in the hardware

Show: the hardware section of the write-up.

> "Ship IMU and calibration with every recording, publish the stereo baseline, and track with the global-shutter pair. That turns this from a research reconstruction into a measurement."
