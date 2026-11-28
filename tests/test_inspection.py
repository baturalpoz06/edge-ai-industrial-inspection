"""Contracts for live inference and bounded replay; GPU demonstration is separate."""
import unittest
import pytest
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
from inspection.registry import verified_category
from inspection.service import validate_rgb, prepare, output_values, stage_times
from inspection.replay import Replay, select_frames
from inspection.display import gui_available, panel


class InspectionTests(unittest.TestCase):
    @pytest.mark.historical
    def test_real_identity_and_threshold(self):
        r=verified_category('bottle')
        self.assertEqual(r['checkpoint_sha256'],'c64b0e0c55775cc06b5c95516dd3f5437bb07de0a22c87647a218240a7438c3f')
        self.assertEqual(r['thresholds']['image'],1.6248717308044434)
        with self.assertRaises(ValueError):verified_category('../bottle')

    def test_rgb_contract(self):
        for a in [None,np.zeros((3,4)),np.zeros((3,4,3)),np.zeros((0,4,3),np.uint8),np.zeros((4,4,4),np.uint8)]:
            with self.assertRaises(ValueError):validate_rgb(a)
        validate_rgb(np.zeros((3,5,3),np.uint8))

    def test_preprocessing_exact(self):
        from baseline.data import preprocess
        a=np.random.default_rng(4).integers(0,256,(35,71,3),dtype=np.uint8)
        np.testing.assert_array_equal(prepare(a),preprocess(Image.fromarray(a),256))

    def test_outputs_and_strict_threshold(self):
        t={'image':2.,'pixel':3.}
        a=np.full((256,256),3,np.float32)
        r=output_values(2.,a,t)
        self.assertEqual(r['decision'],'NORMAL');self.assertFalse(r['mask'].any())
        a[0,0]=3.1
        r=output_values(2.1,a,t)
        self.assertEqual(r['decision'],'ANOMALY');self.assertEqual(r['mask'].sum(),1)
        for bad in [np.full((256,256),np.nan),np.zeros((2,2)),np.full((256,256),np.inf)]:
            with self.assertRaises(ValueError):output_values(2.,bad,t)
        with self.assertRaises(ValueError):output_values(float('nan'),a,t)

    def test_stage_times(self):
        r=stage_times([0.,.001,.003,.007,.008])
        self.assertAlmostEqual(r['processing_ms'],8)
        self.assertAlmostEqual(sum(v for k,v in r.items() if k!='processing_ms'),8)
        with self.assertRaises(ValueError):stage_times([0,2,1,3,4])

    def test_pause_step_resume_stop(self):
        r=Replay([Path('a'),Path('b'),Path('c')])
        self.assertEqual(r.take(),Path('a'))
        r.control('p');self.assertIsNone(r.take())
        r.control('n');self.assertEqual(r.take(),Path('b'));self.assertIsNone(r.take())
        r.control('r');self.assertEqual(r.take(),Path('c'));self.assertTrue(r.done)
        r=Replay([Path('a')]);r.control('q');self.assertTrue(r.done)

    @pytest.mark.requires_research_source
    def test_demo_selection_no_prediction_access(self):
        frames=select_frames('bottle',demo=True)
        self.assertEqual(len(frames),8)
        self.assertEqual([p.parent.name for p in frames],['good']*2+['broken_small']*2+['broken_large']*2+['contamination']*2)
        self.assertEqual(frames[:2],sorted(frames[0].parent.glob('*.png'))[:2])

    def test_source_failures(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            with self.assertRaises(ValueError):select_frames('bottle',folder=p)
            bad=p/'bad.txt';bad.write_text('bad')
            with self.assertRaises(ValueError):select_frames('bottle',image=bad)
        with self.assertRaises(FileNotFoundError):select_frames('bottle',image=Path('/no/such.png'))

    def test_headless_panel(self):
        rgb=np.zeros((256,256,3),np.uint8)
        r=output_values(1.,np.ones((256,256),np.float32),{'image':2.,'pixel':3.})
        r.update(timing={'processing_ms':5},memory={})
        p=panel(rgb,r,{'category':'bottle','checkpoint_sha256':'1234567890abcdef','thresholds':{'image':2.,'pixel':3.}},0.,'sample.png')
        self.assertEqual(p.dtype,np.uint8);self.assertEqual(p.shape[1],1024)
        self.assertGreater(p.shape[0],256)
        with patch('inspection.display.cv2.getBuildInformation',return_value='GUI: NONE'):
            self.assertFalse(gui_available()[0])



class ReliabilityTests(unittest.TestCase):
    @pytest.mark.historical
    def test_checkpoint_corruption_and_category_mismatch(self):
        from inspection import registry
        from multicategory.state import Inconsistent
        actual=registry.digest
        def corrupt(path):
            return '0'*64 if str(path).endswith('memory-bank.pt') else actual(path)
        with patch.object(registry,'digest',side_effect=corrupt):
            with self.assertRaisesRegex(Inconsistent,'Checkpoint'):registry.verified_category('bottle')
        actual_read=registry.read
        def wrong(path):
            r=actual_read(path)
            if str(path).endswith('manifest.json'):
                r['experiments']['bottle/patchcore']['config']['category']='leather'
            return r
        with patch.object(registry,'read',side_effect=wrong):
            with self.assertRaisesRegex(Inconsistent,'Category'):registry.verified_category('bottle')

    def test_cuda_unavailable_never_falls_back(self):
        from inspection.service import InspectionService,InferenceError
        with patch('inspection.service.verified_category',return_value={}),patch('inspection.service.torch.cuda.is_available',return_value=False),patch('inspection.service.frozen.build_model') as build:
            with self.assertRaisesRegex(InferenceError,'no CPU fallback'):InspectionService()
            build.assert_not_called()

    def test_cuda_failure_poisoned_service(self):
        from inspection.service import InspectionService,InferenceError
        service=InspectionService.__new__(InspectionService)
        service.model=object();service.failed=False
        with patch('inspection.service.torch.cuda.synchronize',side_effect=RuntimeError('CUDA OOM')):
            with self.assertRaisesRegex(InferenceError,'CUDA OOM'):service.predict(np.zeros((8,8,3),np.uint8))
        self.assertTrue(service.failed)
        with self.assertRaisesRegex(InferenceError,'closed or failed'):service.predict(np.zeros((8,8,3),np.uint8))

    def test_decode_invalid_missing_and_grayscale(self):
        from inspection.service import decode
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'bad.png';p.write_bytes(b'not an image')
            with self.assertRaises(Exception):decode(p)
            with self.assertRaises(FileNotFoundError):decode(Path(d)/'missing.png')
            p=Path(d)/'gray.png';Image.fromarray(np.zeros((4,7),np.uint8)).save(p)
            self.assertEqual(decode(p).shape,(4,7,3))

    def test_deadlines_do_not_accumulate_backlog(self):
        from inspection.replay import replay_delay
        self.assertAlmostEqual(replay_delay(0,.02,10),.08)
        self.assertEqual(replay_delay(0,2,10),0.)
        for fps in [0,-1,float('nan'),float('inf'),241]:
            with self.assertRaises(ValueError):replay_delay(0,0,fps)

    def test_sealed_run_tamper_detection(self):
        from inspection.app import verify_run
        from multicategory.state import atomic_json,seal,digest,Inconsistent
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);atomic_json(p/'manifest.json',{'sample':1});atomic_json(p/'summary.json',{'frames':1})
            seal(p,{'kind':'inspection replay','manifest_sha256':digest(p/'manifest.json')})
            self.assertEqual(verify_run(p)['frames'],1)
            (p/'summary.json').write_text('{}')
            with self.assertRaises(Inconsistent):verify_run(p)

    @pytest.mark.historical
    def test_preservation_inventory(self):
        import json
        from multicategory.state import digest
        m=json.loads(Path('outputs/task009/preservation.json').read_text())
        bad=[p for p,h in m['sha256'].items() if digest(p)!=h]
        self.assertEqual(bad,[])

    @pytest.mark.requires_research_source
    def test_complete_headless_fallback_with_stub_and_cleanup(self):
        # This is an orchestration test, explicitly not evidence of GPU inference.
        from inspection.app import run,parser,verify_run
        from inspection.registry import REPO
        import uuid,shutil
        class Stub:
            identity={'category':'bottle','checkpoint_sha256':'1'*64,'thresholds':{'image':2.,'pixel':3.}}
            closed=False
            def predict(self,rgb):
                r=output_values(1.,np.ones((256,256),np.float32),self.identity['thresholds'])
                r.update(timing=stage_times([0,.001,.002,.003,.004]),memory={'allocated_bytes':1})
                return r
            def close(self):
                self.closed=True
                return {'ok':True}
        stub=Stub();root=REPO/'outputs/task009'/('unit-'+uuid.uuid4().hex)
        try:
            args=parser().parse_args(['--demo','--limit','1','--warmup','0','--fps','240','--output',str(root)])
            with patch('inspection.app.runtime_environment',return_value={'test_stub':True}),patch('inspection.app.InspectionService',return_value=stub),patch('inspection.app.probe_gui',return_value=(False,'test GUI unavailable')),patch('inspection.app.cv2.namedWindow') as named:
                run(args);named.assert_not_called()
            self.assertTrue(stub.closed)
            self.assertFalse(verify_run(root)['gui_demonstrated'])
            self.assertEqual(verify_run(root)['frames'],1)
        finally:
            # Only disposable outputs created by this test are removed.
            if root.exists():shutil.rmtree(root)


class AdditionalContracts(unittest.TestCase):
    def test_native_gui_probe_failure_is_headless(self):
        import subprocess
        from inspection.display import probe_gui
        with patch('inspection.display.gui_available',return_value=(True,'Qt')),patch('inspection.display.subprocess.run',return_value=subprocess.CompletedProcess([], -6, '', 'display unavailable')):
            ready,reason=probe_gui()
            self.assertFalse(ready);self.assertIn('headless fallback',reason)

    def test_cleanup_does_not_replace_cuda_error(self):
        from inspection.service import InspectionService
        service=InspectionService.__new__(InspectionService);service.model=object()
        with patch('inspection.service.torch.cuda.is_available',return_value=True),patch('inspection.service.torch.cuda.empty_cache',side_effect=RuntimeError('context lost')):
            result=service.close()
        self.assertFalse(result['ok']);self.assertIn('context lost',result['error'])
        self.assertIsNone(service.model);self.assertEqual(service.close(),result)

    def test_folder_enumeration_stops_at_bound(self):
        from inspection.replay import select_frames
        count=[0]
        def files(*args):
            for i in range(20000):
                count[0]+=1
                yield Path(f'{i:05d}.png')
        with patch('inspection.replay.Path.is_dir',return_value=True),patch('inspection.replay.Path.is_file',return_value=True),patch('inspection.replay.Path.rglob',side_effect=files):
            with self.assertRaisesRegex(ValueError,'10000'):select_frames('bottle',folder=Path('/test'))
        self.assertEqual(count[0],10001)

if __name__=='__main__':unittest.main()
