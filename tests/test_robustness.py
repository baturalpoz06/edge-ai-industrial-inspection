"""Prespecified transform, metric, identity and recovery contracts."""
import unittest
import pytest
import numpy as np
from robustness.transforms import apply_rgb,annotation,seed_for,transport_clean_map
from robustness.metrics import rank_histogram,rank_metrics,confusion,decision_summary,macro


class TransformTests(unittest.TestCase):
    def test_brightness_and_clipping(self):
        a=np.full((256,256,3),250,np.uint8);out,meta,sat=apply_rgb(a,{'kind':'brightness','value':1.2},1)
        self.assertTrue((out==255).all());self.assertEqual(meta['new_saturated_pixels'],65536);self.assertTrue(sat.all())
        out,_,_=apply_rgb(a,{'kind':'brightness','value':.8},1);self.assertTrue((out==200).all())
    def test_noise_reproducible_linkage(self):
        a=np.full((256,256,3),128,np.uint8);c={'kind':'noise','value':.02}
        seed=seed_for('bottle','noise_002','bottle/test/good/000.png')
        x=apply_rgb(a,c,seed);y=apply_rgb(a,c,seed)
        np.testing.assert_array_equal(x[0],y[0]);self.assertEqual(x[1],y[1])
        self.assertFalse(np.array_equal(x[0],apply_rgb(a,c,seed+1)[0]))
    def test_blur_and_jpeg(self):
        a=np.full((256,256,3),128,np.uint8)
        np.testing.assert_array_equal(apply_rgb(a,{'kind':'blur','value':2.},1)[0],a)
        impulse=a.copy();impulse[128,128]=255
        b=apply_rgb(impulse,{'kind':'blur','value':1.},1)[0]
        self.assertLess(b[128,128,0],255);self.assertGreater(b[128,129,0],128)
        j,meta,_=apply_rgb(a,{'kind':'jpeg','value':70},1);self.assertEqual(j.shape,a.shape);self.assertEqual(j.dtype,np.uint8);self.assertGreater(meta['jpeg_bytes'],0)
    def test_translation_mask_and_clipping(self):
        m=np.zeros((256,256),np.uint8);m[20:30,252:256]=1
        out,valid,r=annotation(m,{'kind':'translation','value':4})
        self.assertEqual(r['lost_gt_pixels'],40);self.assertFalse(r['eligible']);self.assertEqual(out.sum(),0);self.assertFalse(valid[:,:4].any())
        m[:]=0;m[20:30,100:110]=1
        out,valid,r=annotation(m,{'kind':'translation','value':-4})
        np.testing.assert_array_equal(out[20:30,96:106],np.ones((10,10),np.uint8));self.assertTrue(r['eligible']);self.assertEqual(set(np.unique(out)),{0,1})
    def test_rotation_binary_and_zero_loss(self):
        m=np.zeros((256,256),np.uint8);m[100:110,100:110]=1
        for angle in [5,-5]:
            out,valid,r=annotation(m,{'kind':'rotation','value':angle})
            self.assertTrue(r['eligible']);self.assertGreater(out.sum(),0);self.assertEqual(r['lost_gt_pixels'],0);self.assertEqual(set(np.unique(out)),{0,1})
        a=np.arange(65536,dtype=np.float32).reshape(256,256)
        self.assertEqual(transport_clean_map(a,{'kind':'rotation','value':5}).shape,(256,256))
    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):apply_rgb(np.zeros((4,4,3),np.uint8),{'kind':'brightness','value':1},1)
        with self.assertRaises(ValueError):annotation(np.full((256,256),2,np.uint8),{'kind':'rotation','value':5})


class MetricTests(unittest.TestCase):
    def test_exact_tied_rank_metrics(self):
        from baseline.metrics import binary_metrics
        rng=np.random.default_rng(3);y=rng.integers(0,2,1000,dtype=np.uint8);s=rng.integers(0,20,1000).astype(np.float32)
        h=rank_histogram(y,s);r=rank_metrics(h);expected=binary_metrics(y,s)
        self.assertAlmostEqual(r['auroc'],expected['auroc'],places=13);self.assertAlmostEqual(r['average_precision'],expected['average_precision'],places=13)
        self.assertEqual(int(h['positive'].sum()+h['negative'].sum()),1000)
    def test_undefined_and_empty_iou(self):
        r=rank_metrics(rank_histogram(np.zeros(4,np.uint8),np.ones(4,np.float32)))
        self.assertIsNone(r['auroc']);self.assertIsNone(r['average_precision'])
        c=confusion(np.zeros((2,2),bool),np.zeros((2,2),bool));self.assertIsNone(c['iou']);self.assertIsNone(c['dice'])
    def test_flip_direction_and_existing_false_alarm(self):
        r=decision_summary([0,0,1,1],[2,0,2,0],[2,2,0,0],1.)
        self.assertEqual(r['new_normal_false_alarms'],1);self.assertEqual(r['persistent_normal_false_alarms'],1)
        self.assertEqual(r['predicted_normal_to_anomaly'],1);self.assertEqual(r['predicted_anomaly_to_normal'],1)
        self.assertEqual(r['threshold']['fpr'],1.);self.assertEqual(r['threshold']['recall'],0.)
    def test_macro_equal_category_weight(self):
        r=macro([{'x':0.},{'x':1.},{'x':None}],['x'])
        self.assertEqual(r['x']['macro_mean'],.5);self.assertEqual(r['x']['defined_categories'],2)



class DurableStudyTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        from pathlib import Path
        from PIL import Image
        from multicategory.state import atomic_json,digest
        self.temp=tempfile.TemporaryDirectory();self.base=Path(self.temp.name);self.root=self.base/'study';self.root.mkdir();self.data=self.base/'dataset';self.data.mkdir()
        self.spec={'id':'brightness_080','kind':'brightness','value':.8};self.rows=[];self.samples=[]
        for i,(folder,value) in enumerate([('good',0),('crack',200)]):
            name=f'bottle/test/{folder}/000.png';p=self.data/name;p.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(np.full((256,256,3),value,np.uint8)).save(p)
            rp=self.base/f'reference-{i}';rp.write_bytes(b'fixture reference')
            gt=np.full((256,256),i,np.uint8);a=np.full((256,256),float(i*3),np.float32);score=float(i*3)
            self.samples.append((a,gt,score));self.rows.append({'index':i,'path':name,'label':i,'image_sha256':digest(p),'clean_score':score,'clean_area':int((a>1.5).sum()),'reference_path':str(rp),'reference_sha256':digest(rp)})
        self.identity={'category':'bottle','thresholds':{'image':1.5,'pixel':1.5},'checkpoint_sha256':'a'*64}
        self.m={'categories':{'bottle':{'rows':self.rows,'identity':self.identity,'entry':{}}},'protocol':{'conditions':[self.spec],'diagnostics':{'categories':['bottle']},'parity':{'score_atol':1e-5,'map_atol':1e-5}}}
        atomic_json(self.root/'manifest.json',self.m)
        class Ref:
            def __init__(ref,samples):ref.samples=samples
            def sample(ref,i):return tuple(x.copy() if isinstance(x,np.ndarray) else x for x in ref.samples[i])
        self.ref=Ref(self.samples)
        class Service:
            calls=0
            identity=self.identity
            def __init__(service,category=None):service.calls=0
            def predict(service,rgb):
                service.calls+=1;score=3. if rgb.mean()>100 else 0.;a=np.full((256,256),score,np.float32)
                return {'score':score,'anomaly_map':a,'timing':{'processing_ms':1.,'preprocessing_ms':.1,'h2d_ms':.1,'model_ms':.7,'postprocessing_ms':.1},'memory':{'peak_allocated_bytes':1}}
            def close(service):return {'ok':True}
        self.Service=Service
        from unittest.mock import patch
        self.patches=[patch('robustness.study.Reference',return_value=self.ref),patch('robustness.study.SOURCE',self.data.parent),patch('robustness.study.resources',return_value={'test_fixture':True}),patch('robustness.study.check_sources')]
        # SOURCE is the store parent; study resolves its dataset/ subtree.
        for p in self.patches:p.start()
    def tearDown(self):
        for p in reversed(self.patches):p.stop()
        self.temp.cleanup()
    def run_condition(self,service,retry=False):
        from robustness.study import run_condition
        return run_condition(self.root,self.m,'bottle',self.spec,service,self.ref,retry)
    def test_atomic_condition_resume_skips_model(self):
        s=self.Service();self.assertTrue(self.run_condition(s));self.assertEqual(s.calls,2)
        self.assertFalse(self.run_condition(s));self.assertEqual(s.calls,2)
        self.assertFalse((self.root/'work/bottle/brightness_080').exists())
    def test_corrupt_completed_artifact_rejected(self):
        from multicategory.state import Inconsistent
        s=self.Service();self.run_condition(s)
        (self.root/'conditions/bottle/brightness_080/result.json').write_text('{}')
        with self.assertRaises(Inconsistent):self.run_condition(s)
        self.assertEqual(s.calls,2)
    def test_staged_sealed_promotion_without_inference(self):
        s=self.Service();self.run_condition(s)
        p=self.root/'conditions/bottle/brightness_080';p.rename(p.with_name(p.name+'.staging'))
        self.assertFalse(self.run_condition(s));self.assertEqual(s.calls,2);self.assertTrue(p.exists())
    def test_partial_resume_preserves_failures_and_skips_committed_sample(self):
        class Interrupted(self.Service):
            def predict(service,rgb):
                if service.calls==1:raise KeyboardInterrupt('fixture interruption')
                return super().predict(rgb)
        first=Interrupted()
        with self.assertRaises(KeyboardInterrupt):self.run_condition(first)
        from multicategory.state import Inconsistent
        with self.assertRaises(Inconsistent):self.run_condition(self.Service())
        resumed=self.Service();self.run_condition(resumed,True);self.assertEqual(resumed.calls,1)
        self.assertGreaterEqual(len(list((self.root/'failures').glob('*.json'))),1)
    def test_corrupt_partial_scratch_not_reinferred(self):
        class Interrupted(self.Service):
            def predict(service,rgb):
                if service.calls==1:raise KeyboardInterrupt()
                return super().predict(rgb)
        with self.assertRaises(KeyboardInterrupt):self.run_condition(Interrupted())
        p=self.root/'work/bottle/brightness_080/maps.bin'
        with p.open('r+b') as f:f.write(np.float32(99).tobytes())
        from multicategory.state import Inconsistent
        s=self.Service()
        with self.assertRaises(Inconsistent):self.run_condition(s,True)
        self.assertEqual(s.calls,0)
    def test_wrong_manifest_owner_rejected(self):
        from multicategory.state import atomic_json,Inconsistent
        s=self.Service();self.run_condition(s);atomic_json(self.root/'manifest.json',{'different':True})
        with self.assertRaises(Inconsistent):self.run_condition(s)
    def test_clean_parity_freeze_and_failure(self):
        from unittest.mock import patch
        from robustness.run import parity
        with patch('robustness.run.SOURCE',self.data.parent),patch('robustness.run.Reference',return_value=self.ref),patch('inspection.service.InspectionService',self.Service):
            self.assertTrue(parity(self.root,self.m,'bottle'))
            with patch('inspection.service.InspectionService',side_effect=AssertionError('must skip')):
                self.assertFalse(parity(self.root,self.m,'bottle'))
        # Separate output owns a different fresh parity attempt with a real mismatch.
        other=self.base/'mismatch';other.mkdir()
        from multicategory.state import atomic_json,Inconsistent
        atomic_json(other/'manifest.json',self.m)
        class Bad(self.Service):
            def predict(service,rgb):
                r=super().predict(rgb);r['score']+=.001;return r
        with patch('robustness.run.SOURCE',self.data.parent),patch('robustness.run.Reference',return_value=self.ref),patch('inspection.service.InspectionService',Bad):
            with self.assertRaises(Inconsistent):parity(other,self.m,'bottle')
    def test_admission_exhaustion_marks_blocked(self):
        from unittest.mock import patch
        from robustness.state import read
        s=self.Service()
        with patch('robustness.study.resources',side_effect=MemoryError('fixture headroom')):
            with self.assertRaises(MemoryError):self.run_condition(s)
        self.assertEqual(read(self.root/'status/bottle/brightness_080.json')['status'],'BLOCKED')
        self.assertEqual(s.calls,0);self.assertEqual(len(list((self.root/'failures').glob('*.json'))),1)

    def test_partial_scalar_corruption_is_rejected(self):
        from multicategory.state import atomic_json,Inconsistent
        from robustness.state import read
        class Interrupted(self.Service):
            def predict(service,rgb):
                if service.calls==1:raise KeyboardInterrupt()
                return super().predict(rgb)
        with self.assertRaises(KeyboardInterrupt):self.run_condition(Interrupted())
        path=self.root/'work/bottle/brightness_080/rows/00000.json';commit=read(path)
        commit['row']['score']+=.1;atomic_json(path,commit)
        s=self.Service()
        with self.assertRaisesRegex(Inconsistent,'digest'):self.run_condition(s,True)
        self.assertEqual(s.calls,0)

    def test_published_cleanup_failure_recovers_without_inference(self):
        from unittest.mock import patch
        from robustness.state import read
        s=self.Service()
        with patch('robustness.study.cleanup_work',side_effect=OSError('fixture cleanup failure')):
            with self.assertRaises(OSError):self.run_condition(s)
        self.assertEqual(read(self.root/'status/bottle/brightness_080.json')['status'],'FAILED')
        self.assertEqual(s.calls,2)
        self.assertFalse(self.run_condition(s));self.assertEqual(s.calls,2)
        self.assertEqual(read(self.root/'status/bottle/brightness_080.json')['status'],'COMPLETED')
        self.assertTrue(list((self.root/'failures').glob('*.json')))

    def test_input_hash_and_resource_exhaustion(self):
        from robustness.state import check_all_inputs,resources
        from unittest.mock import patch
        from multicategory.state import Inconsistent,digest
        p=self.data/self.rows[0]['path'];m={'source_sha256':{},'dependencies':{'fixture':1},'input_sha256':{str(p):digest(p)},'preservation_sha256':{}}
        p.write_bytes(b'changed')
        with patch('robustness.state.sources',return_value={}),patch('robustness.state.software_identity',return_value={'fixture':1}):
            with self.assertRaisesRegex(Inconsistent,'Frozen input'):check_all_inputs(m)
        with self.assertRaises(MemoryError):resources(self.root,additional=8*1024**3+1)


class PreservationTests(unittest.TestCase):
    @pytest.mark.historical
    def test_prior_artifacts_unchanged(self):
        import json
        from pathlib import Path
        from multicategory.state import digest
        m=json.loads(Path('outputs/task012/preservation.json').read_text())
        self.assertEqual([name for name,h in m['sha256'].items() if digest(name)!=h],[])

    def test_saturation_metadata_uses_correct_coordinate_scope(self):
        a=np.full((256,256,3),128,np.uint8)
        _,meta,_=apply_rgb(a,{'kind':'translation','value':4},1)
        self.assertIsNone(meta['new_saturated_pixels']);self.assertIsNone(meta['clipped_high_channels'])
        _,meta,_=apply_rgb(a,{'kind':'jpeg','value':70},1)
        self.assertIsNone(meta['clipped_low_channels']);self.assertEqual(meta['new_saturated_pixels'],0)

    def test_dependency_drift_and_empty_resized_annotation(self):
        from robustness.state import check_sources
        from multicategory.state import Inconsistent
        from unittest.mock import patch
        with patch('robustness.state.sources',return_value={}),patch('robustness.state.software_identity',return_value={'changed':2}):
            with self.assertRaisesRegex(Inconsistent,'dependency'):check_sources({'source_sha256':{},'dependencies':{'original':1}})
        gt,valid,g=annotation(np.zeros((256,256),np.uint8),{'kind':'brightness','value':.8},label=1)
        self.assertFalse(g['eligible'])

    def test_geometric_rgb_mask_alignment_and_empty_centroids(self):
        from robustness.metrics import mask_motion
        mask=np.zeros((256,256),np.uint8);mask[100:120,100:120]=1
        rgb=np.repeat(mask[...,None]*255,3,axis=2)
        spec={'kind':'translation','value':4}
        changed,_,_=apply_rgb(rgb,spec,1);gt,valid,info=annotation(mask,spec)
        np.testing.assert_array_equal(changed[...,0]>0,gt>0)
        self.assertTrue(info['eligible']);self.assertIsNone(mask_motion(gt>0,np.zeros_like(valid),valid)['centroid_shift_pixels'])

    def test_eligibility_changes_report_both_denominators(self):
        from robustness.metrics import analyze_rows,confusion
        c=confusion([0,1],[0,1]);rows=[]
        for i,eligible in [(0,True),(1,False)]:
            rows.append({'label':i,'eligible':eligible,'valid_pixels':2,'valid_gt_positive':1,'clean_score':i*2.,'score':i*2.,'clean_area':1,'area':1,
              'geometry':{'lost_gt_pixels':int(not eligible)},'pixel_perturbed':c,'pixel_clean':c,'timing':{'model_ms':1.}})
        r=analyze_rows(rows,1.);self.assertEqual(r['source_annotation_image']['count'],2);self.assertEqual(r['eligible_image']['count'],1)
        self.assertEqual(r['excluded_anomalous_images'],1);self.assertIsNone(r['eligible_image']['ranking']['auroc'])



if __name__=='__main__':unittest.main()
