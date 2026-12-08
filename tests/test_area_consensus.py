import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"z"))
from area_consensus import add_detail_consensus, add_supplemental_consensus, robust_consensus


class AreaConsensusTests(unittest.TestCase):
    def solve(self, heights, visible):
        layers = np.asarray(heights,float)[:,None,None]
        points = np.zeros((*layers.shape,3))
        points[...,2] = 90 - layers
        cameras = [(np.eye(3),np.array([[z]])) for z in visible]
        out = robust_consensus(layers,points,cameras,np.zeros((len(cameras),3)),np.array([0,0,1]),
                               90,.35,np.nanmedian(layers,axis=0),np.zeros((1,1),bool))
        return tuple(a.item() for a in out)

    def test_strict_majority_rejects_outlier(self):
        height, method, votes, rejected = self.solve([9.98,10.04,10.08,14.2],[np.nan]*4)
        self.assertEqual((method,votes,rejected),(2,3,1))
        self.assertAlmostEqual(height,10.04)

    def test_projected_minority_cannot_override_archive_cell(self):
        heights = [1.1217, 1.2883, -5.5733, -12.3492, 1.5208]
        _, method, _, _ = self.solve(heights, [-12.34, -12.36, np.nan, -12.3492, np.nan])
        self.assertEqual(method, 0)

    def test_equal_or_overlapping_groups_remain_conflicting(self):
        for values in ([10,10.1,14,14.1],[10,10.2,10.25,10.45]):
            self.assertEqual(self.solve(values,[np.nan]*4)[1],0)

    def test_single_negative_height_needs_two_other_views(self):
        z = [-12.65,np.nan,np.nan,np.nan]
        self.assertEqual(self.solve(z,[-12.65,-12.63,0,np.nan])[1],0)
        height, method, votes, rejected = self.solve(z,[-12.65,-12.63,0,-12.67])
        self.assertEqual((method,votes,rejected),(3,3,0))
        self.assertAlmostEqual(height,-12.65)

    def test_two_reprojection_hypotheses_do_not_create_a_false_height(self):
        z = [10,10,14,14]
        self.assertEqual(self.solve(z,[10,10,14,14])[1],0)

    def test_supplemental_references_need_distinct_direct_agreement(self):
        blank = np.nan
        layers = np.array([
            [6.8, 8.00, 8.00, 8.00, blank, 8.00],
            [6.9, blank, blank, 8.20, blank, 8.05],
            [blank, blank, blank, blank, blank, 8.10],
            [8.0, 8.08, 8.08, 8.25, 2.00, 10.00],
            [8.1, 8.12, blank, 8.45, 2.10, blank],
            [8.2, 10.0, blank, blank, 1.95, blank],
        ])[:, None, :]
        height = np.array([[6.85, 8., 8., 8.1, blank, 8.05]])
        method = np.array([[1, 0, 0, 0, 0, 0]], dtype=np.uint8)
        support = np.array([[2, 0, 0, 0, 0, 0]])
        rejected = np.zeros_like(support)

        add_supplemental_consensus(layers, 3, .35, height, method, support, rejected)

        np.testing.assert_array_equal(method, [[1, 4, 0, 0, 4, 0]])
        np.testing.assert_array_equal(support, [[2, 3, 0, 0, 3, 0]])
        np.testing.assert_array_equal(rejected, [[0, 1, 0, 0, 0, 0]])
        np.testing.assert_array_equal(height, [[6.85, 8.08, 8., 8.1, 2., 8.05]])

    def test_detail_consensus_requires_both_windows_and_respects_existing_heights(self):
        blank = np.nan
        wide = np.array([[8., blank, 8., 8., 8., 8.], [blank, blank, 6., blank, blank, blank],
                         [blank, blank, blank, blank, blank, blank]])[:, None, :]
        narrow = np.array([[8.07, 8.07, 8.07, 8.07, 8.07, 8.07], [8.14, 8.14, 8.14, 8.14, 8.14, 8.14],
                           [8.01, 8.01, 8.01, blank, 8.01, 8.01]])[:, None, :]
        region = np.array([[True, True, True, True, False, True]])
        height = np.array([[blank, blank, blank, blank, blank, 7.8]])
        method = np.array([[0, 0, 0, 0, 0, 1]], dtype=np.uint8)
        support = np.array([[0, 0, 0, 0, 0, 2]])
        rejected = np.zeros_like(support)

        add_detail_consensus(wide, narrow, region, .35, height, method, support, rejected)

        np.testing.assert_array_equal(method, [[5, 0, 0, 0, 0, 1]])
        np.testing.assert_array_equal(height, [[8.07, blank, blank, blank, blank, 7.8]])
        np.testing.assert_array_equal(support, [[3, 0, 0, 0, 0, 2]])
