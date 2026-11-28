"""Focused Task 018 mathematical and scientific contract fixtures."""
import itertools
import unittest

import numpy as np
import torch

from reference_localization.diagnostics import components, transitions
from reference_localization.fine import (contrast, coordinates, descriptor, fuse, local_match,
                                         retrieve, sparse_reference, unit)
from reference_localization.frontiers import category_bounds, curve, point, shared
from robustness.metrics import rank_histogram, rank_metrics


class FineScaleTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_contrast_excludes_out_of_bounds_and_keeps_zero_finite(self):
        f = torch.zeros(5,5,3)
        f[:,:]=torch.tensor([1.,0.,0.])
        f[0,0]=torch.tensor([0.,1.,0.])
        score = contrast(f)
        self.assertEqual(float(score[0,0]),1)
        self.assertEqual(float(score[-1,-1]),0)
        self.assertTrue(torch.isfinite(contrast(torch.zeros_like(f))).all())

    def test_matching_matches_direct_for_borders_and_partial_chunks(self):
        rng = torch.Generator().manual_seed(18)
        q = unit(torch.randn(6,5,3,generator=rng))
        refs = unit(torch.randn(4,6,5,3,generator=rng))
        pos = list(itertools.product(range(6),range(5)))
        score,arg = local_match(q,refs,*coordinates(6,5,'cpu'),rows=7,trace=True)
        direct = sparse_reference(q,refs,pos)
        torch.testing.assert_close(score.flatten(),direct,rtol=0,atol=3e-7)
        self.assertTrue((arg<100).all())

    def test_retrieval_uses_supplied_path_order_for_exact_cosine_ties(self):
        values = torch.ones((8,8,2))
        v = descriptor(unit(values))
        ids,_ = retrieve(v,v.expand(5,-1),[4,1,0,2,3])
        self.assertEqual(ids,[4,1,0,2])

    def test_fusion_keeps_shared_terms_and_nearest_mapping(self):
        l = torch.arange(4,dtype=torch.float32).reshape(2,2)
        d = torch.full_like(l,3)
        params = {k:{'median':1.,'scale':2.} for k in 'PLD'}
        p = torch.ones(4,4)
        b,c = fuse(p,l,d,params)
        self.assertEqual(float(b[0,0]),-.25)
        self.assertEqual(float(b[1,1]),-.25)
        self.assertEqual(float(b[3,3]),.5)
        torch.testing.assert_close(c-b,torch.full_like(b,.5),atol=0,rtol=0)


class ScientificTests(unittest.TestCase):
    def test_ties_strict_and_shared_endpoint(self):
        x = np.array([4,3,2,1,1,0],np.float32)
        gt = np.array([1,0,1,1,0,0],np.uint8)
        curves = {k:curve(rank_histogram(gt,x),1,1) for k in ('a','b')}
        f = shared(curves,{'a':.5,'b':.5},(.6,.9,1.))
        self.assertEqual(f['recorded_lambda_zero']['categories']['a']['tp'],2)
        self.assertEqual(f['recorded_lambda_zero']['categories']['a']['fp'],1)
        self.assertEqual(f['all_positive']['recall'],1)
        self.assertEqual(f['all_negative']['recall'],0)
        self.assertEqual(f['macro_recall_and_safeguards']['0.9']['iou'],.6)
        self.assertAlmostEqual(rank_metrics(rank_histogram(gt,x))['average_precision'],
                               (1+2/3+3/5)/3)

    def test_independent_bounds_cover_exhaustive_and_macro_differs_from_micro(self):
        a = curve(rank_histogram([1,1,0,1,0],np.array([3,2,2,1,0],np.float32)),0,1)
        b = curve(rank_histogram([0,0,1],np.array([3,2,1],np.float32)),0,1)
        curves = {'a':a,'b':b}
        samples = [point(curves,k) for k in itertools.product(range(len(a['tp'])),range(len(b['tp'])))]
        target = .8
        floors = {'a':.6,'b':.5}
        truth = max(s['iou'] for s in samples if s['recall']>=target and
                    all(s['categories'][k]['recall']>=v for k,v in floors.items()))
        bounds = category_bounds(curves,floors,bins=20,target=target)['macro_recall_and_safeguards']
        self.assertLessEqual(bounds['feasible_lower_iou'],truth)
        self.assertGreaterEqual(bounds['optimistic_upper_iou'],truth)
        chosen = point(curves,[1,0])
        self.assertAlmostEqual(chosen['iou'],1/6)
        self.assertNotEqual(chosen['iou'],1/4)

    def test_component_and_signed_pixel_changes(self):
        y = np.zeros((5,5),bool); y[0,0]=True; y[1,1]=True; y[4,4]=True
        a=np.zeros_like(y); a[0,0]=True; a[2,2]=True
        b=np.zeros_like(y); b[4,4]=True; b[0,4]=True
        parts = components(y,a)
        self.assertEqual(sorted([r['area'] for r in parts]),[1,2])
        self.assertEqual(sorted([r['tp'] for r in parts]),[0,1])
        t = transitions(y,a,b,None)
        self.assertEqual(t['reference_only'],{'gt_positive':1,'gt_negative':1})
        self.assertEqual(t['candidate_only'],{'gt_positive':1,'gt_negative':1})


if __name__ == '__main__':
    unittest.main()
