# Bonn TUM-format observation ledger

This local-only tool records metadata from an already-extracted Bonn RGB-D/TUM-format sequence. It reads `rgb.txt`, `depth.txt`, and `groundtruth.txt`; it does not download, decode or copy media, and its JSON is a timestamp association and asset-availability ledger—not geometry or a synchronization validation.

```sh
python3 scripts/benchmark/bonn_observations.py \
  --rgb /local/sequence/rgb.txt --depth /local/sequence/depth.txt \
  --groundtruth /local/sequence/groundtruth.txt \
  --deadline-seconds 0.02 --output /local/ledger.json
```

The three list files must share the same directory, which is the sequence root. Standard blank lines and `#` comments are ignored. RGB/depth rows are `timestamp relative/path`; groundtruth rows are `timestamp tx ty tz qx qy qz qw`. Timestamps and pose components are parsed as finite decimals. Asset paths are lexical relative POSIX paths; absolute paths, traversal, drive paths and symlinks resolving outside the root are rejected. Missing files are represented with `available: false`, not silently dropped. Malformed rows, duplicate timestamps, unsafe paths, and tied nearest candidates fail with a diagnostic and exit code 2.

Association policy is deterministic and explicit: process RGB observations in listed order, choosing the nearest still-unused depth timestamp at an absolute difference no greater than the inclusive deadline. Equal-distance candidates are rejected. Unmatched RGB/depth observations remain visible. This is an inventory policy, not proof that list order, timestamp proximity, or file availability establishes sensor synchronization. Pose observations retain their independent timestamps; no pose is paired to RGB/depth. Quaternion field order is explicitly `x y z w`. The publisher states that Bonn groundtruth rows are motion-capture marker poses written through a ROS frame swap; mapping them to the RGB-D sensor needs the publisher's `T_ROS` and `T_m` (see [the benchmark protocol](bonn-benchmark-protocol.md)). This ledger does not apply them and does not assert camera-pose semantics.

No extrinsics, pixel geometry, image/depth calibration, pose-frame interpretation, or landmark fitting/checking is performed here. Those belong to downstream work with appropriate evidence. Use only synthetic fixtures in tests; do not add real Bonn files, media, or generated real-sequence ledgers to the repository.

Verify with `uv run --locked --python 3.13 python -m unittest tests.test_bonn_observations -v`. The module and its tests are in the Ruff and Pyright (strict) scope.
