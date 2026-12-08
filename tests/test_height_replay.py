import argparse
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "z"))
import area_height
from measure_height import add_height_args, replay_args
from plot_3d_npz import make_triangles
from stereo import plane_sweep
from scripts.height_replay import single_archive


STANDARD = dict(peak_margin=0.045, texture_ratio=0.045, min_score=0.5, min_texture=2.0)
RELAXED = dict(peak_margin=0, texture_ratio=0, min_score=-1, min_texture=0.5)
TEST_DATUM = dict(normal=[0., 0., 1.], distance=80., ref_position=[0., 0.],
                  table_reference="test floor")


@pytest.mark.parametrize("missing", range(4))
def test_mesh_uses_three_measured_corners_without_filling_missing_one(missing):
    height = np.zeros((2, 2))
    height.flat[missing] = np.nan
    faces = make_triangles(height, np.isfinite(height), .8)
    assert faces.shape == (1, 3)
    assert set(faces[0]) == set(range(4)) - {missing}


def test_mesh_selects_diagonal_that_keeps_the_supported_face_at_a_step():
    height = np.array([[0., 3.], [.4, .2]])
    faces = make_triangles(height, np.ones_like(height, dtype=bool), .8)
    assert faces.shape == (1, 3)
    assert set(faces[0]) == {0, 2, 3}


@pytest.mark.parametrize(
    ("periodic", "thresholds", "expected_z"),
    [(True, STANDARD, None), (True, RELAXED, 0), (False, STANDARD, 8)],
)
def test_replay_matching_rejects_ambiguous_height(periodic, thresholds, expected_z):
    rng = np.random.default_rng(42)
    if periodic:
        ref = np.tile(rng.uniform(30, 190, (8, 4)), (12, 60)).astype(np.float32)
    else:
        ref = rng.uniform(30, 190, (96, 240)).astype(np.float32)
    # At true Z = 8 mm the views shift by 40 px. At Z = 0 they shift by 36 px,
    # so both heights have the same appearance on the 4 px repeat.
    others = [np.roll(ref, -40, axis=1), np.roll(ref, 40, axis=1)]
    K = np.array([[100., 0., 120.], [0., 100., 48.], [0., 0., 1.]])
    translations = np.array([[28.8, 0., 0.], [-28.8, 0., 0.]])
    z, score, valid = plane_sweep(
        ref, others, translations, K, np.array([0., 0., 1.]), 80.,
        np.arange(-3, 10.01, .25), min_views=2, metric="gradient-census",
        peak_margin=thresholds["peak_margin"], texture_ratio=thresholds["texture_ratio"],
        min_score=thresholds["min_score"], min_std=thresholds["min_texture"], workers=1,
    )
    interior = np.s_[16:-16, 52:-52]
    if expected_z is None:
        assert not valid[interior].any()
        assert np.isnan(z[interior]).all()
    else:
        assert valid[interior].all()
        np.testing.assert_allclose(z[interior], expected_z, atol=.1)
        if periodic:
            assert (score[interior] >= .99).all()


@pytest.mark.parametrize("win", [5, 7])
@pytest.mark.parametrize("periodic", [False, True])
def test_focused_stereo_keeps_window_context_and_ambiguity_checks(win, periodic):
    rng = np.random.default_rng(42)
    if periodic:
        ref = np.tile(rng.uniform(30, 190, (8, 4)), (12, 60)).astype(np.float32)
    else:
        ref = rng.uniform(30, 190, (96, 240)).astype(np.float32)
    others = [np.roll(ref, -40, axis=1), np.roll(ref, 40, axis=1)]
    K = np.array([[100., 0., 120.], [0., 100., 48.], [0., 0., 1.]])
    translations = np.array([[28.8, 0., 0.], [-28.8, 0., 0.]])
    inputs = (ref, others, translations, K, np.array([0., 0., 1.]), 80., np.arange(-3, 10.01, .25))
    settings = dict(win=win, min_views=2, metric="gradient-census", workers=1,
                    peak_margin=.045, texture_ratio=.045, min_score=.5, min_std=2.)
    roi = (55, 19, 183, 75)
    interior = np.s_[roi[1]:roi[3], roi[0]:roi[2]]
    diagnostics = {}
    full, _, full_valid = plane_sweep(*inputs, **settings)
    focused, _, valid = plane_sweep(*inputs, **settings, roi=roi, diagnostics=diagnostics)
    np.testing.assert_array_equal(valid[interior], full_valid[interior])
    np.testing.assert_allclose(focused[interior], full[interior], atol=.002)
    assert valid.sum() == valid[interior].sum()
    if periodic:
        assert not valid.any()
        assert (diagnostics["reason"][interior] == 6).mean() > .95
    else:
        assert valid[interior].mean() > .95
        np.testing.assert_allclose(focused[valid], 8., atol=.15)


@pytest.fixture
def replay_cli(tmp_path, monkeypatch):
    main = runpy.run_path(str(ROOT / "run-height-replay.py"))["main"]
    scan = tmp_path / "scan"
    scan.mkdir()
    meta = {"height_settings": RELAXED}
    (scan / "scan.json").write_text(json.dumps(meta), encoding="utf-8")
    out = tmp_path / "output"
    monkeypatch.setattr(sys, "argv", ["run-height-replay.py", "--scan", str(scan), "--out", str(out)])
    return main, out


@pytest.mark.parametrize(("mode", "thresholds"), [("standard", STANDARD), ("experimental-relaxed", RELAXED)])
def test_wrapper_overrides_archived_thresholds_and_stamps_reports(
        replay_cli, monkeypatch, capsys, mode, thresholds):
    main, out = replay_cli
    if mode == "experimental-relaxed":
        monkeypatch.setattr(sys, "argv", [*sys.argv, "--experimental-relaxed"])

    def run(script, *args):
        if script.name == "area_height.py":
            archive = args[0]
            meta = json.loads((archive / "scan.json").read_text(encoding="utf-8"))
            parser = add_height_args(argparse.ArgumentParser())
            parser.add_argument("folder")
            parser.add_argument("--out")
            parser.add_argument("--floor-zero", action="store_true")
            parser.add_argument("--fusion")
            parser.add_argument("--supplemental-references", type=int)
            effective = replay_args(parser, meta, list(map(str, args)))
            assert {key: getattr(effective, key) for key in thresholds} == thresholds
            assert effective.match_metric == "gradient-census"
            assert (effective.below, effective.max_height, effective.min_map_views) == (3, 10, 2)
            assert effective.supplemental_references == (4 if mode == "standard" else 0)
            (out / "base").mkdir()
            (out / "base" / "area.json").write_text(
                json.dumps(dict(confirmed=0, supplemental_references=[6, 8], supplemental_confirmed=3,
                                **TEST_DATUM)), encoding="utf-8")
        else:
            assert script.name == "export_part.py"
            (out / "part-only" / "area.json").write_text('{"confirmed_in_part": 0}', encoding="utf-8")

    monkeypatch.setitem(main.__globals__, "run", run)
    main()
    report = dict(mode=mode, matching_thresholds=thresholds,
                  requested_supplemental_references=4 if mode == "standard" else 0,
                  supplemental_references=[6, 8], supplemental_confirmed=3,
                  datum=dict(source="floor-zero", **TEST_DATUM))
    for folder in ("base", "part-only"):
        assert json.loads((out / folder / "area.json").read_text(encoding="utf-8"))["replay"] == report
    assert json.loads((out / "base-datum.json").read_text(encoding="utf-8")) == TEST_DATUM
    output = capsys.readouterr()
    assert "No confirmed height cells" in output.out
    assert ("can accept false heights" in output.err) == (mode == "experimental-relaxed")


def test_wrapper_does_not_retry_failed_floor_estimation(replay_cli, monkeypatch):
    main, out = replay_cli
    run = Mock(side_effect=subprocess.CalledProcessError(1, ["area_height.py", "--floor-zero"]))
    monkeypatch.setitem(main.__globals__, "run", run)
    with pytest.raises(subprocess.CalledProcessError):
        main()
    run.assert_called_once()
    assert not (out / "part-only").exists()


def test_161800_wrapper_uses_only_the_selected_archive(replay_cli, monkeypatch):
    main, out = replay_cli
    scan = Path(sys.argv[2])
    monkeypatch.setattr(single_archive, "matches", lambda path: path == scan)

    def run(script, *args):
        if script.name == "area_height.py":
            assert args[0] == scan
            assert tuple(args[args.index("--detail-region") + 1:][:4]) == single_archive.DETAIL_REGION
            (out / "base").mkdir()
            report = dict(confirmed=1, **TEST_DATUM)
            (out / "base" / "area.json").write_text(json.dumps(report), encoding="utf-8")
        else:
            assert script.name == "export_part.py"
            assert args == (out / "base", out / "part-before-recovery")

    def recover(input_scan, output, baseline, runner, thresholds, supplemental):
        assert input_scan == scan
        assert output == out and baseline == out / "part-before-recovery"
        assert runner is run and thresholds == STANDARD and supplemental == 4
        part = out / "part-only"
        part.mkdir()
        (part / "area.json").write_text('{"confirmed_in_part": 0}', encoding="utf-8")
        return part

    monkeypatch.setitem(main.__globals__, "run", run)
    monkeypatch.setattr(single_archive, "reconstruct", recover)
    main()
    assert (out / "part-only" / "area.json").is_file()


def test_single_archive_accepts_disjoint_rays_and_keeps_original_heights():
    shape = (21, 21)
    full = np.ones(shape, bool)
    base = dict(height_mm=np.full(shape, 2.), xy_origin=[-5., -5.], cell_mm=.5,
                votes=np.full(shape, 3), spread_mm=np.zeros(shape), layer_height_mm=np.full((3, *shape), 2.))
    meta = dict(area_mm=[10., 10.], agreement_mm=.35, floor_zero={"floor_plane": [0., 0., 0.]}, **TEST_DATUM)
    part_meta = {"floor_band_mm": .1, "floor_sigma_mm": .025}
    measured = full.copy()
    measured[0, :3] = False
    initial = dict(base, confirmed=measured, height_mm=np.where(measured, 2., np.nan), ambiguous_floor=~full)
    nearby = dict(base, confirmed=full, agreeing_views=np.full(shape, 3), confirmation_method=np.ones(shape))
    pairs = np.array([(0, 1), (2, 3), (4, 5), (6, 7), (0, 1), (0, 1)])
    z = np.full((len(pairs), *shape), 2.05, np.float32)
    z[1:4, 0, 1] = np.nan
    z[3, 0, 2] = np.nan
    offsets = np.zeros((*z.shape, 2))
    arrays, stats = single_archive.recover_heights(base, meta, initial, part_meta, nearby, meta,
                                                 z, np.full_like(z, .05), offsets, pairs)
    np.testing.assert_array_equal(arrays["height_mm"][measured], initial["height_mm"][measured])
    np.testing.assert_array_equal(arrays["recovery_pair_count"][0, :3], [4, 0, 3])
    np.testing.assert_array_equal(arrays["recovery_added"][0, :3], [True, False, True])
    assert np.isnan(arrays["height_mm"][0, 1]) and stats["added"] == 2
    for col in (0, 2):
        indices = np.flatnonzero(arrays["recovery_pair_support"][:, 0, col])
        assert len({frame for i in indices for frame in pairs[i]}) == 2 * len(indices)
        assert arrays["height_mm"][0, col] == z[arrays["recovery_source"][0, col], 0, col]


def test_supplemental_replay_preserves_primary_datum_and_heights(tmp_path, monkeypatch):
    positions = np.array([[0., 0.], [1., 0.], [4., 0.], [0., 1.], [1., 0.]])
    normal = np.array([0., 0., 1.])
    meta = dict(ref_index=0, positions=positions, V_cam=np.eye(3)[:, :2], camera_matrix=np.eye(3),
                dist_coeffs=[], model="pinhole", guess=dict(n=normal, d=80., kind="test"))

    def scan(frames, pos, ref, *_args, **_kwargs):
        frame = frames[ref]
        height = np.array([8., 2.]) if frame != 2 else np.array([8., np.nan])
        points = np.column_stack((np.array([[0., 0.], [1., 0.]]) - pos[ref], 80. - height))
        return SimpleNamespace(n_t=normal, d_t=80., ref_kind="test", X=points[None],
                               Ks=np.eye(3), valid=np.isfinite(height)[None], score=np.ones((1, 2)))

    floor_inputs = []

    def fit(height, confirmed, *_):
        floor_inputs.append((height.copy(), confirmed.copy()))
        return {"floor_plane": [0., 0., .25]}

    monkeypatch.setattr(area_height, "ScanResult", scan)
    monkeypatch.setattr(area_height, "floor_offset", fit)
    args = add_height_args(argparse.ArgumentParser()).parse_args(
        ["--references", "2", "--area-mm", "4", "4", "--area-margin", "0", "--cell-mm", "1"])
    args.fusion = "robust"
    args.floor_zero = True
    frames = list(range(len(positions)))
    primary = area_height.reconstruct(frames, meta, args, tmp_path / "primary")
    args.supplemental_references = 4
    expanded = area_height.reconstruct(frames, meta, args, tmp_path / "expanded")

    assert expanded["references"] == [0, 2, 1, 3]
    assert expanded["supplemental_confirmed"] == 1
    assert primary["distance"] == expanded["distance"] == 79.75
    for primary_input, expanded_input in zip(*floor_inputs):
        np.testing.assert_array_equal(primary_input, expanded_input)
    with (np.load(tmp_path / "primary" / "area.npz") as before,
          np.load(tmp_path / "expanded" / "area.npz") as after):
        measured = before["confirmed"]
        added = after["confirmed"] & ~measured
        np.testing.assert_array_equal(after["height_mm"][measured], before["height_mm"][measured])
        np.testing.assert_array_equal(after["height_mm"][added], [1.75])
        np.testing.assert_array_equal(after["confirmation_method"][added], [4])


def test_detail_reconstruction_stays_inside_region_and_preserves_datum(tmp_path, monkeypatch):
    positions = np.array([[0., 0.], [1., 0.], [0., 1.]])
    normal = np.array([0., 0., 1.])
    meta = dict(ref_index=0, positions=positions, V_cam=np.eye(3)[:, :2], camera_matrix=np.eye(3),
                dist_coeffs=[], model="pinhole", guess=dict(n=normal, d=80., kind="test"))

    def scan(frames, pos, ref, *_args, detail=None, **_kwargs):
        assert detail[0] == 7
        heights = np.array([8., 2., 2.])
        points = np.column_stack((np.array([[0., 0.], [1., 0.], [2., 0.]]) - pos[ref], 80. - heights))
        valid = np.array([[True, frames[ref] == 0, frames[ref] == 0]])
        return SimpleNamespace(n_t=normal, d_t=80., ref_kind="test", X=points[None],
                               Ks=np.eye(3), valid=valid, score=np.ones((1, 3)), detail_points=points)

    monkeypatch.setattr(area_height, "ScanResult", scan)
    args = add_height_args(argparse.ArgumentParser()).parse_args(
        ["--references", "3", "--area-mm", "6", "6", "--area-margin", "0", "--cell-mm", "1"])
    args.fusion = "robust"
    args.detail_region = [1., 0., 1., 2.]
    result = area_height.reconstruct([0, 1, 2], meta, args, tmp_path / "area", datum_from=TEST_DATUM)
    assert result["distance"] == 80.
    assert result["detail"]["confirmed"] == 1
    with np.load(tmp_path / "area" / "area.npz") as grid:
        np.testing.assert_array_equal(grid["confirmation_method"][3, 3:6], [1, 5, 0])
        np.testing.assert_array_equal(grid["confirmed_height_mm"][3, 3:6], [8., 2., np.nan])


def test_wrapper_uses_explicit_datum_for_original_and_copy(replay_cli, tmp_path, monkeypatch):
    main, _ = replay_cli
    scan = tmp_path / "scan"
    renamed = tmp_path / "renamed"
    shutil.copytree(scan, renamed)
    datum_path = tmp_path / "floor.json"
    datum_path.write_text(json.dumps(TEST_DATUM), encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    def run(script, *args):
        if script.name == "area_height.py":
            assert args[1:3] == ("--datum-from", datum_path)
            assert "--floor-zero" not in args
            base = args[args.index("--out") + 1]
            base.mkdir()
            (base / "area.json").write_text(
                json.dumps(dict(confirmed=0, **TEST_DATUM)), encoding="utf-8")
        else:
            assert script.name == "export_part.py"
            (args[1] / "area.json").write_text('{"confirmed_in_part": 0}', encoding="utf-8")

    monkeypatch.setitem(main.__globals__, "run", run)
    for source in (scan, renamed):
        out = tmp_path / f"out-{source.name}"
        monkeypatch.setattr(sys, "argv", ["run-height-replay.py", "--scan", source.name,
                                          "--out", out.name, "--datum-from", datum_path.name])
        main()
        assert json.loads((out / "base-datum.json").read_text(encoding="utf-8")) == TEST_DATUM
        for folder in ("base", "part-only"):
            result = json.loads((out / folder / "area.json").read_text(encoding="utf-8"))
            assert result["replay"]["datum"] == dict(source="explicit", **TEST_DATUM)


@pytest.mark.parametrize(("field", "value"), [
    ("ref_position", [0.01, 0.]),
    ("ref_position", [[0., 0.]]),
    ("normal", [0., 0., -1.]),
    ("normal", [0., 0., 2.]),
    ("normal", [0., 0., float("nan")]),
    ("distance", 0.),
    ("distance", float("inf")),
])
def test_area_cli_rejects_incompatible_datum_before_stereo(tmp_path, monkeypatch, capsys, field, value):
    datum_path = tmp_path / "floor.json"
    datum_path.write_text(json.dumps({**TEST_DATUM, field: value}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["area_height.py", str(tmp_path), "--datum-from", str(datum_path),
                                     "--out", str(tmp_path / "area")])
    monkeypatch.setattr(area_height, "load_scan", Mock(return_value=([], {
        "positions": [[0., 0.]], "ref_index": 0,
    })))
    scan_result = Mock()
    monkeypatch.setattr(area_height, "ScanResult", scan_result)
    with pytest.raises(SystemExit) as error:
        area_height.main()
    assert error.value.code == 1
    assert f"--datum-from: {field}" in capsys.readouterr().err
    scan_result.assert_not_called()


@pytest.mark.parametrize("contents", ["{", "null"])
def test_area_cli_rejects_bad_datum_file_before_loading_scan(tmp_path, monkeypatch, capsys, contents):
    datum_path = tmp_path / "floor.json"
    datum_path.write_text(contents, encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["area_height.py", str(tmp_path), "--datum-from", str(datum_path),
                                     "--out", str(tmp_path / "area")])
    load_scan = Mock()
    monkeypatch.setattr(area_height, "load_scan", load_scan)
    with pytest.raises(SystemExit) as error:
        area_height.main()
    assert error.value.code == 1
    assert "--datum-from:" in capsys.readouterr().err
    load_scan.assert_not_called()


def test_area_reports_missing_floor_support_and_suggests_explicit_datum(tmp_path, monkeypatch):
    args = add_height_args(argparse.ArgumentParser()).parse_args(
        ["--references", "2", "--area-mm", "4", "4", "--area-margin", "1", "--cell-mm", "1"])
    args.floor_zero = True
    meta = dict(positions=[[0., 0.], [1., 0.]], ref_index=0, V_cam=np.eye(3)[:, :2],
                camera_matrix=np.eye(3), dist_coeffs=[], model="pinhole",
                guess=dict(n=[0., 0., 1.], d=80., kind="test"))
    normal = np.array([0., 0., 1.])
    first = argparse.Namespace(n_t=normal, d_t=80., ref_kind="test",
                               X=np.array([[[0., 0., 78.]]]), valid=np.ones((1, 1), dtype=bool))
    other = argparse.Namespace(X=np.array([[[-1., 0., 78.]]]), valid=first.valid)
    monkeypatch.setattr(area_height, "ScanResult", Mock(return_value=other))
    out = tmp_path / "area"
    with pytest.raises(ValueError, match="Не удалось оценить уровень пола.*--datum-from"):
        area_height.reconstruct([None, None], meta, args, out, first_scan=first)
    assert not out.exists()
