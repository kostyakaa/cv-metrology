"""Offline tests: no camera or serial connection is constructed."""
import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "z"))
from measure_height import HeightTool, Abort, ScanResult, add_height_args
from stereo import find_objects, local_table, plane_homography, plane_sweep
from survey_markers import add_survey_args


class PlanningTests(unittest.TestCase):
    def tool(self):
        t = HeightTool.__new__(HeightTool)
        t.args = add_height_args(argparse.ArgumentParser()).parse_args([])
        t.backlash_comp = 0.2
        t.size = (1920, 1080)
        t.K = np.array([[1100., 0, 960], [0, 1100, 540], [0, 0, 1]])
        t.V = np.array([[1., 0], [0, 1], [0, 0]])
        t.rect = argparse.Namespace(valid=np.ones((1080, 1920), bool))
        t.expected = lambda: {0: [0, 0], 1: [280, 0], 2: [280, 92], 3: [0, 92]}
        t.plane_guess = lambda c: ((np.array([0., 0, 1]), 70., "test"), None)
        t.checked = []
        t.check_target = lambda p: t.checked.append(np.array(p))
        return t

    def test_center_and_edges(self):
        for start in ([140, 46], [0, 0], [280, 92], [0, 46]):
            t = self.tool()
            c = np.array(start, float)
            positions = np.array(t.plan_scan(c))
            self.assertEqual(len(np.unique(positions, axis=0)), 25)
            self.assertTrue(np.any(np.linalg.norm(positions - c, axis=1) < 1e-8))
            self.assertGreaterEqual(t.scan_plan['min_pair_overlap'], t.args.min_overlap)
            self.assertTrue(np.all(np.array(t.checked) >= [-5, -5]))
            self.assertTrue(np.all(np.array(t.checked) <= [285, 97]))
            self.assertLessEqual(t.scan_plan['actual_step_mm'], 16)
            if start == [140, 46]:
                self.assertTrue(np.all(np.ptp(positions, axis=0) > 24))

    def test_reject_before_motion(self):
        for key, value in [('grid', 4), ('baseline', float('nan')), ('max_height', 70),
                           ('min_overlap', 0), ('map_views', 2), ('map_views', 25),
                           ('scan_frames', 0), ('sweep_step', 0)]:
            t = self.tool()
            setattr(t.args, key, value)
            with self.assertRaises(Abort):
                t.plan_scan(np.array([140., 46]))
        t = self.tool()
        t.expected = lambda: {}
        with self.assertRaises(Abort):
            t.plan_scan(np.array([140., 46]))


class TableDatumTests(unittest.TestCase):
    def setUp(self):
        self.frames = [np.zeros((140, 140), np.float32) for _ in range(3)]
        self.positions = [[-2., 0.], [1., 0.], [0., 0.]]
        self.ref = 2
        self.K = np.array([[200., 0., 70.], [0., 200., 70.], [0., 0., 1.]])
        self.D = np.zeros(5)
        self.V = np.eye(3)[:, :2]
        self.normal = np.array([0., 0., 1.])
        self.guess = (self.normal, 80., "уровень метки при k")
        self.plane = (self.normal, 80.)
        self.height = np.full((70, 70), 2., np.float32)
        self.valid = np.ones_like(self.height, dtype=bool)

    def args(self, *extra):
        return add_height_args(argparse.ArgumentParser()).parse_args(
            ["--no-fill", "--min-map-views", "2", *extra])

    def scan(self, args, plane):
        return ScanResult(self.frames, self.positions, self.ref, self.K, self.D, "pinhole",
                          self.V, self.guess, plane, args, log=lambda _: None)

    def test_part_covering_frame_uses_saved_datum_for_map_and_click(self):
        with patch("measure_height.plane_sweep", return_value=(self.height, self.height, self.valid)):
            scan = self.scan(self.args(), self.plane)
        np.testing.assert_array_equal(scan.ht, self.height)
        self.assertIn("сохранённая плоскость меток", scan.to_json()["ref_kind"])
        with patch("measure_height.refine_point", return_value={"error": "test"}) as refine:
            scan.measure((70, 70))
        np.testing.assert_array_equal(refine.call_args.args[4], self.normal)
        self.assertEqual(refine.call_args.args[5], 80.)

    def test_fit_uses_only_measured_table_roi(self):
        roi = np.s_[2:47, 2:52]
        self.height[roi] = -.5
        self.valid[2, 2] = False
        self.height[2, 2] = 2.
        with patch("measure_height.plane_sweep", return_value=(self.height, self.height, self.valid)):
            scan = self.scan(self.args("--table-roi", "2", "2", "50", "45"), self.plane)
        self.assertIn("ROI стола", scan.ref_kind)
        self.assertAlmostEqual(scan.d_t, 80.5)
        self.assertAlmostEqual(float(scan.ht[60, 60]), 2.5)
        self.assertTrue(np.isnan(scan.ht[2, 2]))

    def test_unusable_roi_falls_back_to_saved_plane_or_approximate_guess(self):
        for plane in (self.plane, None):
            with self.subTest(saved_plane=plane is not None):
                with patch("measure_height.plane_sweep", return_value=(self.height, self.height, self.valid)):
                    scan = self.scan(self.args("--table-roi", "0", "0", "10", "10"), plane)
                np.testing.assert_array_equal(scan.ht, self.height)
                report = scan.to_json()
                self.assertIn("Недостаточно", " ".join(report["notes"]))
                if plane is not None:
                    self.assertIn("сохранённая плоскость меток", report["ref_kind"])
                else:
                    self.assertIn("приблизительн", report["ref_kind"])
                    self.assertIn("уровень метки при k", report["ref_kind"])
                    self.assertIn("не измерена", " ".join(report["notes"]))

    def test_area_reuses_main_datum_and_honors_explicit_override(self):
        from area_height import reconstruct

        args = self.args("--area-mm", "8", "8", "--area-margin", "0", "--cell-mm", "1",
                         "--references", "2")
        meta = dict(ref_index=self.ref, positions=self.positions, V_cam=self.V, camera_matrix=self.K,
                    dist_coeffs=self.D, model="pinhole", guess=dict(n=self.normal, d=80., kind=self.guess[2]),
                    global_plane=dict(n=self.normal, d=80.))
        override = dict(normal=self.normal, distance=81., table_reference="явная опора",
                        ref_position=self.positions[self.ref])
        with tempfile.TemporaryDirectory() as temp, patch(
                "measure_height.plane_sweep", return_value=(self.height, self.height, self.valid)) as sweep:
            root = Path(temp)
            first = self.scan(args, self.plane)
            reused = reconstruct(self.frames, meta, args, root / "reused", first_scan=first)
            offline = reconstruct(self.frames, meta, args, root / "offline")
            args.floor_zero = True
            explicit = reconstruct(self.frames, meta, args, root / "explicit", datum_from=override)
            args.floor_zero = False
            np.testing.assert_array_equal(sweep.call_args_list[0].args[2], sweep.call_args_list[2].args[2])
            self.assertEqual(reused["table_reference"], first.ref_kind)
            self.assertEqual(offline["table_reference"], first.ref_kind)
            self.assertAlmostEqual(offline["distance"], 80.)
            self.assertEqual(explicit["table_reference"], "явная опора")
            self.assertNotIn("floor_zero", explicit)
            with (np.load(root / "reused" / "area.npz") as live_grid,
                  np.load(root / "offline" / "area.npz") as offline_grid,
                  np.load(root / "explicit" / "area.npz") as explicit_grid):
                self.assertTrue(offline_grid["confirmed"].any())
                np.testing.assert_array_equal(live_grid["confirmed"], offline_grid["confirmed"])
                np.testing.assert_array_equal(live_grid["height_mm"], offline_grid["height_mm"])
                np.testing.assert_allclose(offline_grid["height_mm"][offline_grid["confirmed"]], 2.)
                np.testing.assert_allclose(explicit_grid["height_mm"][explicit_grid["confirmed"]], 3.)

            self.height[2:47, 2:52] = -.5
            args.table_roi = [[2, 2, 50, 45]]
            with patch("measure_height.local_table", wraps=local_table) as fit:
                roi_result = reconstruct(self.frames, meta, args, root / "roi")
            fit.assert_called_once()
            np.testing.assert_array_equal(fit.call_args.args[2], self.height == -.5)
            self.assertIn("ROI стола", roi_result["table_reference"])
            self.assertAlmostEqual(roi_result["distance"], 80.5)


class ReconstructionTests(unittest.TestCase):
    def test_marker_depth_counts_only_views_supporting_selected_height(self):
        from stereo import refine_point

        k = np.array([[80., 0, 50], [0, 80., 50], [0, 0, 1.]])
        image = np.random.default_rng(1).integers(0, 256, (100, 100), dtype=np.uint8)
        heights = np.arange(-2., 2.01, .1)
        peak = np.exp(-(heights ** 2))
        rival = np.exp(-((heights - 1.5) ** 2))
        clipped = np.where(heights >= -0.01, peak, np.nan)
        for curves, edge, support in (([peak, peak, peak, rival], False, 3),
                                      ([clipped] * 4, True, 4)):
            with patch('stereo._sample', side_effect=curves):
                result = refine_point(image, [image] * 4, [[2, 0, 0]] * 4, k, [0, 0, 1],
                                      80., [50, 50], -2., 2., step=.1, inspect_secondary_peak=True)
            self.assertEqual(result['at_range_edge'], edge)
            self.assertEqual(sum(result['inlier_views']), support)

    def test_capture_only_saves_raw_frames_without_reconstruction(self):
        tool = HeightTool.__new__(HeightTool)
        tool.args = add_height_args(add_survey_args(argparse.ArgumentParser())).parse_args(["--capture-only"])
        tool.require_grbl = Mock()
        tool.A = np.eye(2)
        tool.position = Mock(return_value=np.zeros(2))
        tool.plan_scan = Mock(return_value=[np.zeros(2)])
        tool.scan_plan = dict(actual_step_mm=12, min_pair_overlap=.5)
        tool.confirm = Mock(return_value=True)
        tool.backlash_comp = .2
        tool.move = Mock()
        tool.move_approach = Mock()
        tool.capture = Mock(return_value=np.full((6, 8), 42.5, np.float32))
        tool.last_capture = dict(received_s=[1.0])
        tool.grbl = argparse.Namespace(reported_position=[0., 0., 42.], reported_frame="MPos")
        tool.plane_guess = Mock(return_value=((np.array([0., 0., 1.]), 84., "test"), None))
        tool.K = np.eye(3)
        tool.D = np.zeros(5)
        tool.V = np.eye(3)[:, :2]
        tool.calib_name, tool.calib_model, tool.profile_id, tool.focus = "camera.json", "pinhole", "test", 185
        tool.say = Mock()
        tool.scan = object()
        with tempfile.TemporaryDirectory() as folder, patch("measure_height.ScanResult") as reconstruct:
            tool.scans_dir = Path(folder)
            self.assertIsNone(tool.scan_here())
            reconstruct.assert_not_called()
            self.assertIsNone(tool.scan)
            meta = json.loads((tool.scan_folder / "scan.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["captures"][0]["status_xyz"], [0., 0., 42.])
            image = cv2.imread(str(tool.scan_folder / "frame_00.png"), cv2.IMREAD_UNCHANGED)
            self.assertEqual(image.dtype, np.uint16)
            self.assertEqual(image[0, 0], 10880)

    def test_marker_profile_distinguishes_a_shoulder_from_a_second_height(self):
        from stereo import secondary_peak_margin

        heights = np.linspace(-4, 4, 801)
        smooth_peak = .90 - .06875 * heights**2
        best_index = int(smooth_peak.argmax())
        shoulder = smooth_peak[best_index] - max(smooth_peak[np.abs(heights) >= .8])
        self.assertAlmostEqual(shoulder, .044, delta=.002)
        self.assertIsNone(secondary_peak_margin(heights, smooth_peak, best_index))
        two_peaks = np.maximum(smooth_peak, .875 - (heights - 1.6)**2)
        self.assertAlmostEqual(secondary_peak_margin(heights, two_peaks, best_index), .025)

    def test_supported_surface_ignores_isolated_high_spikes(self):
        h = np.full((45,81),np.nan,dtype=np.float32)
        h[7:36,7:70:3] = 10.0
        h[7:36,8:70:3] = 10.05
        h[21,24:65:5] = 21
        [part] = find_objects(h,np.isfinite(h), min_area_px=100)
        self.assertAlmostEqual(part['height_top'],10,delta=.06)
        self.assertLess(part['height_max'],11)

    def test_view_count_above_uint8_limit(self):
        rng = np.random.default_rng(11)
        texture = rng.uniform(0, 255, (60, 88)).astype(np.float32)
        ref = texture[:, :80]
        other = texture[:, 4:84]
        K = np.array([[64., 0, 40], [0, 64, 30], [0, 0, 1]])
        # Shift is exactly 4 px at depth 64 (height 6).
        h, _, valid = plane_sweep(ref, [other] * 260, [np.array([4., 0, 0])] * 260,
                                  K, np.array([0., 0, 1]), 70, [2., 6., 10.],
                                  min_views=256, workers=1)
        self.assertTrue(valid[30, 40])
        self.assertAlmostEqual(float(h[30, 40]), 6, delta=.7)

    def test_known_plane_more_views_and_larger_baseline(self):
        rng = np.random.default_rng(42)
        texture = cv2.GaussianBlur(rng.uniform(0, 255, (600, 800)).astype(np.float32), (3, 3), 0)
        K = np.array([[180., 0, 160], [0, 180, 90], [0, 0, 1]])
        n = np.array([0., 0, 1])
        # Render a large textured plane at height 8 mm above a table 70 mm away.
        xx, yy = np.meshgrid(np.arange(320), np.arange(180))
        def render(o):
            x = (xx + 200 + 180 * o[0] / 62).astype(np.float32)
            y = (yy + 200 + 180 * o[1] / 62).astype(np.float32)
            return cv2.remap(texture, x, y, cv2.INTER_LINEAR) + rng.normal(0, 1, xx.shape).astype(np.float32)
        ref = render([0, 0, 0])
        for grid, step, minimum in [(3, 12, 2), (5, 16, 4)]:
            coords = (np.arange(grid) - grid // 2) * step
            Os = [np.array([x, y, 0.]) for y in coords for x in coords if x or y]
            h, score, valid = plane_sweep(ref, [render(o) for o in Os], Os, K, n, 70,
                                         np.arange(5, 11.01, .25), min_views=minimum)
            core = np.zeros_like(valid)
            core[40:-40, 60:-60] = True
            self.assertGreater(np.mean(valid[core]), .95)
            error = np.sqrt(np.mean((h[valid & core] - 8) ** 2))
            self.assertLess(error, .1)
            print(f'{grid}x{grid}, step {step}: synthetic flat-plane RMS {error:.4f} mm')
        # Four-view threshold must not accept a pixel seen in only three views.
        h, _, valid = plane_sweep(ref, [ref] * 3, [np.zeros(3)] * 3, K, n, 70,
                                  np.arange(5, 11.01, .25), min_views=4)
        self.assertFalse(valid.any())


if __name__ == '__main__':
    unittest.main()
