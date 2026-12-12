# Screen recording script (target 4 minutes)

Before recording: start the viewer (`cd viewer && npm run dev`) and open these in tabs or terminal panes:
- the top-down PNGs and change reports
- the sample's `cloud.ply` and its object inventory, in the viewer
- the README

Show only blurred outputs. Never show raw footage with people in it.

## 0:00–0:20 · What this is

> "This pipeline turns walks from a worn camera into a coloured 3D map, a top-down plan, an object list linked to blurred source frames, and a report of what changed between two walks. Every stage writes its own measurements and says when it fails."

Show: the README's command table.

## 0:20–1:10 · The map (Parts B and D)

Show: the viewer with the LiDAR sample cloud. Orbit once. Then show `topdown.png`.

> "This is an iPhone LiDAR walk. Depth back-projected through the phone's own poses, no refinement: 1.5 million points in 19 seconds on a laptop CPU. The floor is fitted, 0.4 degrees off the phone's up axis, and the plan is drawn on that fitted floor."

> "One trap here: the video file hides its first frame, so a default decoder puts every colour one frame late. I decode raw samples and check the pairing with an image test before applying colour."

## 1:10–1:50 · Accuracy (Part C)

Show: the Bonn laser table in the write-up.

> "I couldn't tape-measure Ordo's store, so I measured against a laser scan of a public dataset. One walk passes with 1.7 cm median error; the other fails at 3.1. Over a 5.3 m distance the map is 14 cm short, about 3% too small, and I haven't isolated why. The thresholds were set before the run."

## 1:50–2:40 · Objects (Part E)

Show: the viewer. Choose `.orchestration/objects-sample/context.ply`, `inventory.json` and every file in `frames/`, then click two objects so their blurred evidence frames appear. Rehearse this once before recording.

> "Each detection is placed in 3D through depth and pose, then merged across frames. 32 objects in 11 classes. Each one links back to the frames that saw it, with people blurred before anything is saved. It isn't perfect: this 'refrigerator' is a cabinet."

`[PENDING: supermarket inventory, 20 seconds]`

## 2:40–3:30 · Change (Part F)

Show: `change_report.md` for Bonn and one late Bonn frame with only the box on the floor. Don't show the contact sheet: the person's face is unblurred in it.

> "Here someone carries in a box and leaves it. My first version flagged the person, not the box. Now the person is marked transient, and the box shows up in the right place. But it's 54 voxels against a noise level of 57, so the report doesn't claim it. That's the honest result."

`[PENDING: supermarket change across the three walks]`

## 3:30–4:00 · What I'd change in the hardware

Show: the hardware section of the write-up.

> "Ordo's clips have no IMU and no calibration, so scale, gravity and the fisheye model all had to be estimated. Ship those with every recording, publish the stereo baseline, and track with the global-shutter pair. That turns this from a research reconstruction into a measurement."
