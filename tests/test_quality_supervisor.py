"""Focused inspection, deterministic geometry and selective-count fixtures."""
import unittest
from unittest.mock import PropertyMock,patch

import numpy as np

from quality_supervisor.corruption import affine,apply,geometry,validity
from quality_supervisor.metrics import risk_curve,selective,wilson
from quality_supervisor.protocol import conditions
from quality_supervisor.quality import directional,measurements,normal_scales
from quality_supervisor.service import QualitySupervisor,RawPrediction


class CorruptionTests(unittest.TestCase):
    def test_noise_is_source_seeded_and_repeatable(self):
        rgb=np.full((512,512,3),100,np.uint8)
        n=conditions()['noise_002']
        a,x=apply(rgb,n,'bottle','bottle/test/good/a.png')
        b,y=apply(rgb,n,'bottle','bottle/test/good/a.png')
        _,z=apply(rgb,n,'bottle','bottle/test/good/b.png')
        np.testing.assert_equal(a,b)
        self.assertEqual(x['rgb_sha256'],y['rgb_sha256'])
        self.assertNotEqual(x['rgb_sha256'],z['rgb_sha256'])

    def test_jpeg_and_brightness_clipping_match_fixed_frame_contract(self):
        rgb=np.full((512,512,3),250,np.uint8)
        all_cases=conditions()
        b,m=apply(rgb,all_cases['brightness_120'],'carpet','path')
        self.assertEqual(m['clipped_high_channels'],rgb.size)
        self.assertTrue((b==255).all())
        x,h=apply(rgb,all_cases['jpeg_70'],'carpet','path')
        y,k=apply(rgb,all_cases['jpeg_70'],'carpet','path')
        self.assertEqual(x.shape,rgb.shape)
        self.assertEqual(h,k)
        np.testing.assert_equal(x,y)

    def test_displacement_units_and_lost_support(self):
        p=conditions()['translate_px_p4']; f=conditions()['translate_fov_p4']
        self.assertEqual(affine(p,512)[0,2],4)
        self.assertEqual(affine(p,256)[0,2],2)
        self.assertEqual(affine(f,256)[0,2],4)
        roi=validity(f)
        self.assertFalse(roi[:,:4].any())
        self.assertTrue(roi[:,4:].all())
        g=np.zeros((256,256),bool)
        g[20,10:12]=True
        m,q=geometry(g,f,roi,True)
        self.assertTrue(m[20,14:16].all())
        self.assertTrue(q['eligible'])
        g[20,255]=True
        m,q=geometry(g,f,roi,True)
        self.assertEqual(q['lost_gt'],1)
        self.assertFalse(q['eligible'])
        self.assertFalse(m[:,:4].any())

    def test_rotation_retains_center_mask_and_reports_border_roi(self):
        cfg=conditions()['rotate_p5']
        roi=validity(cfg)
        self.assertFalse(roi[0,0])
        g=np.zeros((256,256),bool); g[120:137,120:137]=True
        m,q=geometry(g,cfg,roi,True)
        self.assertTrue(q['eligible'])
        self.assertGreater(m.sum(),0)
        self.assertEqual(q['lost_gt'],0)


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.rgb=np.full((512,512,3),127,np.uint8)
        self.profile={'indicators':[{'feature':'luma_mean','direction':-1,'reason':'UNDEREXPOSURE'}],
                      'scales':{'luma_mean':{'center':.6,'upper_scale':.1,'lower_scale':.1}}}
        self.calls=[]
        self.raw=RawPrediction(2.,'ANOMALY',np.ones((256,256),np.float32),np.ones((256,256),bool))
        def predict(rgb):
            self.calls.append(rgb.shape)
            return self.raw
        self.s=QualitySupervisor('bottle',self.profile,2.,predict)

    def test_three_state_and_exact_threshold_tie(self):
        with patch('quality_supervisor.service.risks',return_value=(2.,{'UNDEREXPOSURE':2.})):
            d=self.s.inspect(self.rgb)
        self.assertIs(d.raw,self.raw)
        self.assertEqual(d.operational_decision,'ANOMALY')
        self.assertTrue(d.as_dict()['segmentation_available'])
        with patch('quality_supervisor.service.risks',return_value=(2.1,{'UNDEREXPOSURE':2.1})):
            f=self.s.inspect(self.rgb)
        self.assertEqual(f.operational_decision,'UNRELIABLE')
        self.assertEqual(f.reason_codes,('UNDEREXPOSURE',))
        self.assertIsNone(f.as_dict()['raw_anomaly_score'])
        self.assertIsNone(f.as_dict()['raw_image_decision'])
        self.assertFalse(f.as_dict()['segmentation_available'])
        self.assertEqual(self.calls,[(512,512,3)])
        normal=QualitySupervisor('bottle',self.profile,2.,
              lambda _:RawPrediction(0.,'NORMAL',self.raw.score_map,self.raw.mask))
        self.assertEqual(normal.inspect(self.rgb).operational_decision,'NORMAL')

    def test_invalid_input_and_nonfinite_measurement_are_gated(self):
        a=self.s.inspect(self.rgb.astype(np.float32))
        self.assertEqual(a.reason_codes,('INVALID_INPUT',))
        with patch('quality_supervisor.quality.Measures.luma_mean',new_callable=PropertyMock,return_value=np.inf):
            a=self.s.inspect(self.rgb)
        self.assertEqual(a.reason_codes,('QUALITY_MEASUREMENT_INVALID',))
        self.assertEqual(a.operational_decision,'UNRELIABLE')
        self.assertEqual(self.calls,[])

    def test_flat_surfaces_have_finite_measures_and_nonzero_scaling(self):
        raw=measurements(self.rgb,prepared=True)
        scales=normal_scales([raw]*8)
        self.assertTrue(all(np.isfinite(list(raw.values()))))
        self.assertTrue(all(x['upper_scale']>0 and x['lower_scale']>0 for x in scales.values()))
        self.assertEqual(directional(raw['luma_mean'],scales['luma_mean'],1),0.)


class ScientificContractTests(unittest.TestCase):
    def test_rejected_defects_are_never_true_positives(self):
        q=selective([True,True,True,False],[True,True,False,True],[True,False,True,False])
        self.assertEqual(q['accepted_correctly_detected_defects'],1)
        self.assertEqual(q['accepted_missed_defects'],1)
        self.assertEqual(q['rejected_defects'],1)
        self.assertEqual(q['accepted_defect_recall'],.5)
        self.assertEqual(q['full_cohort_defect_detection'],1/3)
        self.assertEqual(q['coverage'],.5)

    def test_risk_curve_groups_equal_scores_and_includes_locked_cut(self):
        q=risk_curve([0,1,1,0],[0,1,0,1],[1.,2.,2.,3.],[2.]*4)
        self.assertEqual(q['locked']['accepted'],3)
        self.assertEqual(q['locked']['accepted_errors'],1)
        self.assertEqual([x['accepted'] for x in q['points']],[0,1,3,4])
        self.assertIsNone(q['points'][0]['accepted_risk'])
        self.assertLess(wilson(121,6)[0],6/121)
        self.assertGreater(wilson(121,6)[1],6/121)


if __name__=='__main__':
    unittest.main()
