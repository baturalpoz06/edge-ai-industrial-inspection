"""Focused contracts for Task 014 spatial measurements."""

import unittest

import numpy as np

from robustness.metrics import rank_histogram, rank_metrics
from spatial_diagnosis.metrics import curve, mask_metrics, native_support, pooled, spatial_geometry, spatial_row, strata
from spatial_diagnosis.visuals import choose


class SpatialDiagnosisTests(unittest.TestCase):
    def test_asymmetric_mask_counts(self):
        gt = np.array([1,1,0,0,0,0],dtype=bool)
        pred = np.array([1,0,1,1,0,0],dtype=bool)
        result = mask_metrics(gt,pred)
        self.assertEqual(tuple(result[k] for k in ('tp','fp','fn','tn')),(1,2,1,2))
        self.assertEqual(result['area_ratio'],1.5)
        self.assertEqual(result['precision'],1/3)
        self.assertEqual(result['recall'],.5)
        self.assertEqual(result['iou'],.25)
        self.assertEqual(result['dice'],.4)

    def test_normal_and_empty_union(self):
        gt = np.zeros((4,4),dtype=bool)
        result = mask_metrics(gt,gt)
        self.assertIsNone(result['iou'])
        self.assertIsNone(result['area_ratio'])
        self.assertIsNone(spatial_geometry(gt))
        row = {**result,**spatial_row(gt,gt,gt.astype(np.float32),None,result)}
        self.assertIsNone(row['fp_distance_bins'])
        self.assertEqual(pooled([row])['fpr'],0)
        self.assertIsNone(pooled([])['fpr'])

    def test_euclidean_boundary_bins_and_conservation(self):
        gt = np.zeros((80,80),dtype=bool)
        gt[0,0] = True
        pred = gt.copy()
        pred[0,[4,8,16,32,64,65]] = True
        value = mask_metrics(gt,pred)
        result = spatial_row(gt,pred,np.ones(gt.shape,np.float32),spatial_geometry(gt),value)
        self.assertEqual(result['fp_distance_bins'],[1,1,1,1,1,1])
        self.assertEqual(sum(result['eligible_distance_bins']),gt.size-1)
        self.assertEqual(result['score_regions']['inside'],{'count':1,'mean':1.0})

    def test_size_stratum_edges(self):
        areas = (0,1,256,257,1024,1025)
        self.assertEqual([strata(a) for a in areas],['normal','small','small','medium','medium','large'])

    def test_native_support_matches_pixel_fp(self):
        gt = np.zeros((256,256),dtype=bool)
        gt[:8,:8] = True
        gt[10,10] = True
        grid = np.zeros((32,32),dtype=np.float32)
        grid[0,0] = grid[1,1] = grid[2,2] = 2
        grid[3,3] = 1
        support = native_support(gt,grid,1)
        self.assertEqual(support['positive_tiles'],3)
        self.assertEqual(support['fp_pixels_in_positive_empty_tiles'],64)
        self.assertEqual(support['fp_pixels_in_positive_mixed_tiles'],63)
        pixels = np.repeat(np.repeat(grid,8,axis=0),8,axis=1)>1
        self.assertEqual(mask_metrics(gt,pixels)['fp'],127)

    def test_tied_scores_and_strict_operating_points(self):
        gt = np.array([0,1,0,1],dtype=np.uint8)
        scores = np.array([1,1,0,2],dtype=np.float32)
        hist = rank_histogram(gt,scores)
        self.assertEqual(rank_metrics(hist)['auroc'],.875)
        points = curve(hist,1,2)['operating_points']
        self.assertEqual(points['frozen'],{'threshold':1.0,'precision':1.0,'recall':.5,'iou':.5,'fpr':0.0})
        self.assertIsNone(points['calibrated']['precision'])
        self.assertEqual(points['calibrated']['recall'],0)

    def test_sampled_pr_includes_top_single_prediction(self):
        scores = np.arange(4096,dtype=np.float32)
        labels = (scores%2==1).astype(np.uint8)
        points = curve(rank_histogram(labels,scores),1,2)['pr']
        top_only = next(point for point in points if point['threshold']==4094)
        self.assertEqual(top_only['recall'],1/2048)
        self.assertEqual(top_only['precision'],1.0)

    def test_visual_selection_uses_frozen_tie_rule(self):
        rows = [{'path':name,'ground_truth_pixels':area,'fp':fp} for name,area,fp in (
            ('d',10,20),('c',10,20),('a',0,80),('b',20,3),
        )]
        self.assertEqual(choose(rows),{'normal':'a','smallest GT':'c','largest GT':'b','highest baseline FP':'c'})


if __name__ == '__main__':
    unittest.main()
