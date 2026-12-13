# Screen recording script (target 4.5 minutes)

The viewers are Ordo's reviewers. In under five minutes they decide whether this works on their footage, whether the numbers can be trusted, and whether I can judge my own system. So every segment has the same shape: **claim**, **evidence on screen**, **limit**. A segment with no visible evidence gets cut; a segment with no limit reads as overclaiming.

## Before recording

Run nothing live: the joint model alone took 5 hours. Open these first:

- the viewer: `cd viewer && npm run dev`, then open the printed local URL
- the README and `docs/submission/writeup.md` on GitHub
- `docs/validation/bonn-distances.md` and `docs/validation/change.md` on GitHub

Viewer files to pick, rehearsed once (loads take a few seconds):

| Segment | Cloud | Add |
|---|---|---|
| Their store in 3D | `.orchestration/ordo-run/joint/cloud.ply` | `.orchestration/ordo-run/joint/scene.json` |
| Objects | `.orchestration/ordo-run/mono/cloud.ply` | `.orchestration/objects-v2/mono/inventory.json`, then every file in `.orchestration/objects-v2/mono/frames/` |

Privacy: show only blurred outputs. Never show the raw videos, anything under `.orchestration/ordo-run/work/`, or the Bonn contact sheet (the person's face is unblurred in it). Check every evidence frame you click before the final take.

Recording: GNOME's built-in recorder (Print Screen, then the video icon) or OBS for microphone control. Record at 1080p with the browser zoomed so text is readable. Read the lines below close to word for word, move the mouse to whatever you're talking about, and stop at two takes.

## 0:00–0:20 · What this is

- **Claim:** one pipeline turns your three walks into a 3D map, an object list linked to blurred frames, and a change report, and every stage measures itself.
- **Show:** the "What it does" diagram in the README on GitHub.
- **Limit:** none yet; this is the map of the talk.

> "This turns your three supermarket walks into one 3D map, an object list where every object links back to blurred frames, and a report of what changed between walks. Every stage writes its own measurements and says when it fails."

## 0:20–1:20 · Your store in 3D (Parts A, B)

- **Claim:** all three walks went into one model, so they share a frame.
- **Show:** the viewer with the joint cloud and `scene.json`. Orbit slowly once, then press Top-down so the three paths show.
- **Limit:** the scale is estimated.

> "These are your three walks: mono, global-shutter stereo and rolling-shutter stereo, all fisheye with no calibration or IMU. One joint model registered all 2,173 frames at 1.17 pixels of error. One model means the three walks share a frame by construction; registering separate models to each other failed. The lines are the three paths."

> "There's no stereo baseline, so the scale is estimated: camera height, both stereo baselines, shelf height and aisle width agree on 1.78 metres per map unit, give or take about 15%. One number from you, the baseline, makes it a measurement."

## 1:20–1:50 · Why it's built this way

- **Claim:** each stage recovers one thing the footage lacks and is checked against something independent.
- **Show:** the first-principles table at the top of the write-up.
- **Limit:** the checks for pose and geometry come from public data.

> "To place anything in 3D, every frame needs four things: where the camera was, how far each pixel is, a frame shared with the other walks, and a scale. Your footage gives none of them directly. So each stage recovers one, and each is checked against something the pipeline didn't make."

## 1:50–2:30 · Accuracy and drift (Part C)

- **Claim:** the method is accurate to a couple of centimetres where ground truth exists.
- **Show:** the results table in the write-up, then the distance table in `docs/validation/bonn-distances.md`.
- **Limit:** measured on a public room, not your store; corners are only good to about 6 cm.

> "I couldn't tape-measure your store, so I used a public room with a laser scan, and fixed the pass marks before the run. The cloud is 1.7 cm from the laser at the median. I picked walls and corners from the laser first, then measured the maps: wall to wall over 5.3 metres is 2 cm short, corner to corner 7.6. My first corner fit said 14 cm, so corners are only good to about 6 cm."

> "For drift I tracked the same room from video and depth alone, with no loop closure, against motion capture. Where the camera really returns to its start, the estimate is 1.5 metres off. Every small error adds up, which is why the device needs an IMU and the map needs loop closure."

## 2:30–3:20 · Objects you can click (Part E)

- **Claim:** one physical object is one instance, and each links to the frames that saw it.
- **Show:** the viewer with the mono cloud, `objects-v2/mono/inventory.json` and its `frames/`. Click a shelf run, a shopping basket and the fire extinguisher so their blurred evidence frames appear.
- **Limit:** nobody has reviewed the detections; the weak beverage detections are unchecked.

> "Each detection is placed in 3D through the map's poses and merged across frames. One shelf was being counted as five to ten sections, so sections that touch in a straight line become one shelf run. On the mono walk that's 38 confident objects in 6 classes: shelf runs, baskets, a cart, fridges and a fire extinguisher. Each one links to the frames that saw it, and people are blurred before anything is saved. Below that confidence there are about 80 weak beverage detections I haven't checked."

## 3:20–4:00 · Change, including what didn't work (Part F)

- **Claim:** change detection knows its own noise level and won't claim a change below it.
- **Show:** the Bonn section of `docs/validation/change.md`, then the "Ordo supermarket walks" section.
- **Limit:** no usable result on your walks, and Bonn isn't a blind test.

> "On a test room, someone carries in a box and leaves. The person is marked as passing through and the box is found in the right place, but at 54 voxels against a noise level of 57, the report doesn't claim it."

> "On your walks, shelves don't move, so I use them to measure the noise: the same shelf disagrees by about a metre between walks. Nothing smaller than about five metres could be detected, so I claim no change, and the report says why."

## 4:00–4:30 · What to change in the hardware (Part D)

- **Claim:** these recommendations come from measurements on your footage.
- **Show:** the hardware section of the write-up.
- **Limit:** exposure time can't be read from the files.

> "Measured on your footage: the files have no IMU, blur comes from turning rather than walking, and the rolling-shutter cameras skew by up to 6.7 milliseconds while global shutter shows none. So: record IMU and calibration with the video, track with the global-shutter pair, cap exposure, and publish the stereo baseline."

## 4:30–4:40 · Where everything is

- **Show:** the README on GitHub, scrolled to the Results table.

> "Commands, results and every caveat are in the README and the validation docs."

## After recording

Watch it once at full screen: no raw footage, no unblurred face, every number readable. Upload it to the same Google Drive folder as the data and outputs zips.
