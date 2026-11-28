"""Focused Task 015 tests for cardinality, paired metrics, and scope."""

import unittest

import numpy as np

from high_resolution_patchcore.compare import fp_counts, image_metrics, paired
from high_resolution_patchcore.protocol import CARDINALITY, CANDIDATES, ratio_for_cardinality


class HighResolutionPatchCoreTests(unittest.TestCase):
    def test_installed_ratio_selects_exact_historical_cardinality(self):
        for fit_count,k in zip((168,196,224,256), CARDINALITY.values(), strict=True):
            for size in CANDIDATES:
                n = fit_count*(size//8)**2
                self.assertEqual(int(n*ratio_for_cardinality(n,k)),k)

    def test_ratio_rejects_invalid_counts(self):
        for n,k in ((0,0),(100,0),(4,5)):
            with self.assertRaises(ValueError):
                ratio_for_cardinality(n,k)

    def test_image_metrics_use_strict_threshold(self):
        paths = ['carpet/test/good/000.png','carpet/test/bad/000.png','carpet/test/bad/001.png']
        result = image_metrics(paths,np.array([1.,1.,2.]),1.)
        self.assertEqual((result['tp'],result['tn'],result['fp'],result['fn']),(1,1,0,1))
        self.assertEqual(result['recall'],.5)
        self.assertEqual(result['iou'],.5)
        self.assertEqual(result['dice'],2/3)

    @staticmethod
    def row(path='bottle/test/broken/000.png', stratum='small', **updates):
        return {'path':path,'stratum':stratum,'ground_truth_pixels':8,
                'iou':.25,'dice':.4,'recall':.5,'precision':1/3,
                'fp':8,'fn':4,'predicted_pixels':12,'area_ratio':1.5,
                'fp_distance_bins':[3,1,1,0,1,2],**updates}

    def test_geometric_bands_and_paired_conservation(self):
        before = self.row()
        after = self.row(iou=.5,fp=4,predicted_pixels=8,area_ratio=1.,
                         fp_distance_bins=[1,1,1,0,1,0])
        self.assertEqual(fp_counts(before),(4,3))
        groups,rows = paired([before],[after])
        self.assertEqual(rows[0]['fp_within_8px'],-2)
        self.assertEqual(rows[0]['fp_over_32px'],-2)
        self.assertEqual(rows[0]['fp'],-4)
        self.assertEqual(groups['anomalous']['iou']['better'],1)
        self.assertEqual(groups['large']['images'],0)

    def test_paired_rejects_path_or_gt_change(self):
        with self.assertRaises(ValueError):
            paired([self.row()],[self.row(path='different')])
        with self.assertRaises(ValueError):
            paired([self.row()],[self.row(ground_truth_pixels=9)])

    def test_normal_rows_do_not_get_defect_distances(self):
        normal = self.row(path='bottle/test/good/000.png',stratum='normal',
                          ground_truth_pixels=0,fp_distance_bins=None,iou=None,area_ratio=None)
        self.assertEqual(fp_counts(normal),(None,None))
        groups,rows = paired([normal],[normal])
        self.assertIsNone(rows[0]['iou'])
        self.assertNotIn('iou',groups['normal'])
        self.assertEqual(groups['normal']['fp']['distribution']['mean'],0.)


if __name__ == '__main__':
    unittest.main()
