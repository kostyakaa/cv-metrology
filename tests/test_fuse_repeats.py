import numpy as np

from scripts.height_replay.fuse_repeats import fuse, map_repeat


def test_repeat_review_keeps_provenance_and_does_not_promote_conflicting_modes():
    absent = np.nan
    expected = np.array([[1, 2, 3, 5, 4, 0, 0, 0, 0, 1]])
    base = np.array([[4., absent, absent, absent, absent, absent, absent, absent, 4., 4.]])
    part = dict(height_mm=base, confirmed=np.isfinite(base))
    layers = np.array([[[4., 7., 7., absent, 7., 7., 7., absent, 4., 4.]],
                       [[4., 7.1, 3., absent, absent, absent, absent, absent, 4., 4.]]])
    near = np.array([[2., 7., 7.1, absent, absent, 7., absent, 7., 7., 7.]])
    repeat = np.array([[4., absent, 7., 7., 7., 3., 3., absent, 7., 7.]])
    direct = np.array([[True, True, True, True, True, True, True, False, True, True]])
    region = np.ones_like(direct)

    repeat_can_veto = np.array([[True, True, True, True, True, True, True, True, True, False]])
    z, provenance, disagreement, review = fuse(
        part, layers, near, np.isfinite(near), direct, repeat, region, .35, repeat_can_veto)

    np.testing.assert_array_equal(provenance, expected)
    np.testing.assert_array_equal(z, [[4., 7., 7.1, 7., 7., absent, absent, absent, absent, 4.]])
    np.testing.assert_array_equal(disagreement, [[True, False, False, False, False, True, True, False, True, True]])
    np.testing.assert_array_equal(review, [[False, False, False, False, False, False, False, False, True, False]])


def test_repeat_grid_uses_measured_cells_and_converts_floor_datum():
    target = dict(height_mm=np.zeros((2, 3)), xy_origin=[0., 0.], cell_mm=.5)
    source = dict(height_mm=np.array([[8., 7.], [6., 5.]]), xy_origin=[.62, .08], cell_mm=.5,
                  confirmed=np.array([[True, True], [False, True]]),
                  ambiguous_floor=np.array([[False, True], [False, False]]))
    mapped, shift = map_repeat(target, source, np.full((2, 2), 1.), np.full((2, 3), .25))
    np.testing.assert_array_equal(mapped, [[np.nan, 7.25, np.nan], [np.nan, np.nan, 4.25]])
    np.testing.assert_allclose(shift, np.hypot(.12, .08))
