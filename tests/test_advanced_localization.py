"""Focused development, map, and tiled geometry contracts for Task 016."""
import unittest
import numpy as np
import torch

from advanced_localization.gpu import axes,weight_grid
from advanced_localization.maps import calibrate,edge_blend,mask,normal_scale,raster,score_map
from advanced_localization.protocol import partitions
from advanced_localization.synthetic import defect
from advanced_localization.visuals import bounds


class Task016Tests(unittest.TestCase):
    def test_fitting_partitions_are_source_disjoint_and_deterministic(self):
        names=[f'carpet/train/good/{i:03}.png' for i in range(168)]
        plan=partitions(names,'carpet')
        self.assertEqual(plan,partitions(names[::-1],'carpet'))
        self.assertEqual(sum(len(v) for v in plan.values()),len(names))
        self.assertEqual(len(set().union(*(set(v) for v in plan.values()))),len(names))
        self.assertEqual(tuple(map(len,plan.values()))[:3],(16,12,64))

    def test_synthetic_is_repeatable_and_outside_mask_is_unchanged(self):
        rgb=np.random.default_rng(12).integers(0,256,(192,224,3),dtype=np.uint8)
        families=set()
        for i in range(20):
            path=f'leather/train/good/{i:03}.png'
            a,g,meta=defect(rgb,path,0)
            b,h,other=defect(rgb,path,0)
            np.testing.assert_array_equal(a,b)
            np.testing.assert_array_equal(g,h)
            np.testing.assert_array_equal(a[g==0],rgb[g==0])
            self.assertTrue(g.any())
            self.assertEqual(meta,other)
            families.add(meta['family'])
        self.assertEqual(len(families),4)

    def test_tile_coverage_and_lattice(self):
        for grid in (48,96):
            weight=weight_grid(grid,'cpu')
            covering=torch.zeros((grid*2,grid*2))
            for y in (0,grid//2,grid):
                for x in (0,grid//2,grid):
                    covering[y:y+grid,x:x+grid]+=weight
            self.assertTrue(torch.all(covering>0))
            self.assertEqual(len(set(axes(grid,8))),8)

    def test_nearest_projection_and_reflect_blur_constant(self):
        a=np.arange(4,dtype=np.float32).reshape(2,2)
        np.testing.assert_array_equal(raster(a,4,0),np.repeat(np.repeat(a,2,0),2,1))
        np.testing.assert_allclose(raster(np.ones((5,5),np.float32),15,4),1.)

    def test_strict_cut_and_small_high_seed_preservation(self):
        a=np.zeros((8,8),np.float32)
        a[0,0],a[0,1],a[6,6]=2,1,.9
        self.assertEqual(calibrate([a,a/2],{'quantile':.95}),2.)
        self.assertEqual(int(mask(a,1.,{'mask':'closing'}).sum()),1)
        h=mask(a,1.,{'mask':'hysteresis','low_ratio':.85})
        self.assertTrue(h[0,1])
        self.assertFalse(h[6,6])

    def test_fusion_normalizes_different_affine_score_scales(self):
        a=np.arange(16,dtype=np.float32).reshape(4,4)
        b=a*7+31
        fused=score_map([a,b],[.7,.3],[normal_scale(a),normal_scale(b)],4,{'sigma':0})
        s,d=normal_scale(a)
        np.testing.assert_allclose(fused,(a-s)/d,atol=1e-6)
        np.testing.assert_allclose(edge_blend(np.ones((4,4),np.float32),a/16),1.)

    def test_zoom_stays_in_common_geometry(self):
        g=np.zeros((256,256),bool)
        g[0,255]=True
        self.assertEqual(bounds(g),(224,0,256,32))


if __name__=='__main__':
    unittest.main()
