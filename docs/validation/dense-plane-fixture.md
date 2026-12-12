# Synthetic dense-plane fixture

`python3 scripts/geometry/dense_plane_fixture.py` writes the deterministic
`dense_plane_fixture.json` beside its generator. The fixture interface is
`make_fixture()` in `scripts/geometry/dense_plane_fixture.py`.

It describes one 4×3 RGB-D image with aligned colour/depth, pinhole intrinsics
in pixels, depth in metres, an identity camera-to-world transform (camera x
right/y down/z forward; world x east/y up/z north), and supported floor-up
`(0, 1, 0)`. The observed plane is z=2 m. Pixel colour is a deterministic
coordinate pattern. One zero-depth pixel is explicitly invalid and unsupported;
the other eleven pixels are observed/supported. Support here is fixture
expectation only, not an algorithmic coverage result. The test checks the
interface fields and an independently calculable pinhole coordinate.

Run with `python3 -m unittest tests.test_dense_plane_fixture -v`. This oracle
verifies neither real capture coverage nor dense reconstruction output. It
uses no real media and does not implement production reconstruction.
