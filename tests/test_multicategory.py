"""Crash recovery and fixed multi-category protocol acceptance contracts."""
import json
from pathlib import Path
import tempfile
import unittest
from multicategory.state import atomic_json, seal, inspect_stage, publish, Inconsistent, capacity, classify_failure
from multicategory.protocol import split_category, benchmark_order, aggregate


class ProtocolTests(unittest.TestCase):
    def test_all_splits_and_bottle(self):
        for category,n in [('toothbrush',60),('hazelnut',391),('cable',224)]:
            names=[f'{category}/train/good/{i:03}.png' for i in range(n)]
            a,b=split_category(names,category)
            self.assertEqual(len(b),int(.2*n));self.assertFalse(set(a)&set(b))
            self.assertEqual((a,b),split_category(names[::-1],category))
        a,b=split_category(['bottle/train/good/a.png','bottle/train/good/b.png'],'bottle',(['bottle/train/good/b.png'],['bottle/train/good/a.png']))
        self.assertEqual(a,['bottle/train/good/b.png'])
        with self.assertRaises(ValueError):split_category(['cable/test/good/000.png'],'cable')

    def test_order_balanced_and_aggregation(self):
        self.assertEqual(benchmark_order(0),['patchcore','padim'])
        self.assertEqual(benchmark_order(1),['padim','patchcore'])
        r=aggregate([{'x':1.},{'x':None},{'x':.5}],['x'])['x']
        self.assertEqual(r,{'macro_mean':.75,'median':.75,'min':.5,'max':1.,'defined_categories':2,'total_categories':3})


class RecoveryTests(unittest.TestCase):
    def test_missing_corrupt_and_hash(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);s=p/'staging';s.mkdir();(s/'model.pt').write_bytes(b'model')
            seal(s,{'stage':'fit'});publish(s,p/'fit')
            self.assertEqual(inspect_stage(p/'fit')['stage'],'fit')
            with self.assertRaises(FileExistsError):publish(p/'fit',p/'fit')
            (p/'fit/model.pt').write_bytes(b'corrupt')
            with self.assertRaises(Inconsistent):inspect_stage(p/'fit')
            (p/'fit/model.pt').unlink()
            with self.assertRaises(Inconsistent):inspect_stage(p/'fit')

    def test_interrupted_fit_and_evaluation(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);s=p/'evaluation.staging';s.mkdir()
            atomic_json(s/'sample0.json',{'score':3})
            self.assertIsNone(inspect_stage(s))
            self.assertEqual(json.loads((s/'sample0.json').read_text()),{'score':3})
            # A durable receipt before directory promotion is recovered without rerunning.
            seal(s,{'stage':'evaluation'});publish(s,p/'evaluation')
            self.assertEqual(inspect_stage(p/'evaluation')['stage'],'evaluation')
            self.assertFalse((p/'fit').exists())

    def test_capacity_and_failure_classification(self):
        with self.assertRaises(MemoryError):capacity(12*1024**3,1024**4,1024**4)
        with self.assertRaises(MemoryError):capacity(0,1,1024**4)
        self.assertEqual(classify_failure(Inconsistent('hash changed')),'SYSTEMIC')
        self.assertEqual(classify_failure(MemoryError('capacity')),'SYSTEMIC')
        self.assertEqual(classify_failure(ValueError('isolated fit')),'ISOLATED')


class RuntimeRecoveryTests(unittest.TestCase):
    def test_covariance_chunking_rank_deficiency_equivalent(self):
        import torch
        from anomalib.models.components.stats import MultiVariateGaussian
        from multicategory.runtime import fit_gaussian_chunks
        torch.set_num_threads(2);torch.manual_seed(42)
        x=torch.randn(6,100,2,2)
        a,b,conditioning=fit_gaussian_chunks(x,chunk=2,device='cpu')
        g=MultiVariateGaussian();g.fit(x)
        torch.testing.assert_close(a,g.mean)
        torch.testing.assert_close(b,g.inv_covariance,rtol=1e-4,atol=1e-4)
        self.assertEqual(conditioning['empirical_covariance_rank_upper_bound'],5)

    def test_actual_evaluation_resume_does_not_repeat_saved_predictions(self):
        import torch
        import numpy as np
        from unittest.mock import patch,Mock
        from types import SimpleNamespace
        from multicategory import runtime as r
        entry={'category':'cable','model':'patchcore','config':{},'calibration':['cable/train/good/c.png'],'test':['cable/test/good/000.png','cable/test/cut/000.png']}
        batch=SimpleNamespace(pred_score=torch.tensor([2.]),anomaly_map=torch.ones(1,1,256,256))
        with tempfile.TemporaryDirectory() as d:
            exp=Path(d);out=exp/'evaluation.staging';out.mkdir()
            atomic_json(exp/'fit/result.json',{'model_sha256':'a'*64})
            atomic_json(exp/'calibration/result.json',{'thresholds':{'image':1.}})
            with patch.object(r,'load_model',return_value=Mock()),patch.object(r,'load_mask',return_value=np.zeros((256,256),np.uint8)),patch.object(r,'checked_prediction',side_effect=[batch,KeyboardInterrupt()]):
                with self.assertRaises(KeyboardInterrupt):r.evaluation(out,exp,entry,{},exp)
            saved=(out/'samples/00000.npz').read_bytes()
            with patch.object(r,'load_model',return_value=Mock()),patch.object(r,'load_mask',return_value=np.zeros((256,256),np.uint8)),patch.object(r,'checked_prediction',return_value=batch) as predict:
                r.evaluation(out,exp,entry,{},exp)
                self.assertEqual(predict.call_count,1)
            self.assertEqual(saved,(out/'samples/00000.npz').read_bytes())
            with (out/'samples/00000.npz').open('wb') as f:f.write(b'corrupt')
            with self.assertRaises(Exception):r.sample_read(out/'samples/00000.npz',entry['test'][0],'a'*64)

    def test_actual_pipeline_recovers_fit_and_skips_published(self):
        from unittest.mock import patch
        from multicategory import runtime as r
        entry={'category':'cable','model':'patchcore','config':{}}
        snap={'gpu_free_total_bytes':[10*1024**3,10*1024**3]}
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);exp=root/'experiments/cable/patchcore';exp.mkdir(parents=True)
            atomic_json(root/'manifest.json',{})
            attempts=[]
            def fitting(out,*args):
                attempts.append(1)
                if not (out/'partial.json').exists():
                    atomic_json(out/'partial.json',{'preserved':True});raise KeyboardInterrupt()
                atomic_json(out/'result.json',{'model':'complete'})
            with patch.object(r.pc,'initialize',return_value={}),patch.object(r.pc,'memory',return_value={}),patch.object(r,'snapshot',return_value=snap),patch.object(r,'fit',side_effect=fitting):
                with self.assertRaises(KeyboardInterrupt):r.execute_stages(root,entry,exp,{},'fit')
                r.execute_stages(root,entry,exp,{},'fit')
                r.execute_stages(root,entry,exp,{},'fit')
            self.assertEqual(len(attempts),2)
            self.assertIsNotNone(inspect_stage(exp/'fit'))
            self.assertTrue(list(exp.glob('failure-fit-*.json')))

    def test_direct_coreset_matches_installed_subsample(self):
        import torch
        import numpy as np
        from anomalib.models.image.patchcore.torch_model import PatchcoreModel
        from anomalib.models.components.sampling import KCenterGreedy
        torch.set_num_threads(2);torch.manual_seed(42);x=torch.randn(64,32)
        model=PatchcoreModel.__new__(PatchcoreModel);torch.nn.Module.__init__(model)
        model.register_buffer('memory_bank',torch.empty(0));model.embedding_store=[x[:32],x[32:]]
        torch.manual_seed(42);np.random.seed(42);model.subsample_embedding(.1)
        torch.manual_seed(42);np.random.seed(42);actual=KCenterGreedy(x,.1).sample_coreset()
        torch.testing.assert_close(model.memory_bank,actual,rtol=0,atol=0)

    def test_receipt_binding_rejects_wrong_manifest_and_owner(self):
        from multicategory.state import bound_stage
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);atomic_json(p/'data.json',{})
            seal(p,{'stage':'fit','category':'cable','model':'padim','manifest_sha256':'aaa'})
            self.assertIsNotNone(bound_stage(p,'aaa','cable','padim','fit'))
            for args in [('bbb','cable','padim','fit'),('aaa','bottle','padim','fit'),('aaa','cable','patchcore','fit')]:
                with self.assertRaises(Inconsistent):bound_stage(p,*args)

    def test_data_mutation_after_preflight_rejected_at_admission(self):
        from unittest.mock import patch
        from multicategory import runtime as r
        from multicategory.state import digest
        with tempfile.TemporaryDirectory() as d:
            store=Path(d);p=store/'dataset/cable/train/good/000.png';p.parent.mkdir(parents=True);p.write_bytes(b'original')
            atomic_json(store/'dataset-validation.json',{'files':[{'path':'cable/train/good/000.png','sha256':digest(p)}]})
            entry={'train':['cable/train/good/000.png'],'calibration':[],'test':[]}
            with patch.object(r,'SOURCE',store):
                r.verify_category_inputs(entry)
                p.write_bytes(b'changed after preflight')
                with self.assertRaises(ValueError):r.verify_category_inputs(entry)

    def test_unsealed_checkpoint_wrong_category_or_manifest_rejected(self):
        import torch
        from multicategory import runtime as r
        from multicategory.state import digest,atomic_file
        import hashlib
        state={'memory_bank':torch.ones(10,1536)}
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);out=root/'fit.staging';out.mkdir();atomic_json(root/'manifest.json',{})
            metadata={'manifest_sha256':digest(root/'manifest.json'),'category':'cable','model':'patchcore','config_sha256':'abc','tensor_hashes':{'memory_bank':hashlib.sha256(state['memory_bank'].numpy().tobytes()).hexdigest()}}
            atomic_file(out/'model.pt',lambda f:torch.save({'state':state,'metadata':metadata},f))
            atomic_json(out/'result.json',{'model_sha256':digest(out/'model.pt'),**metadata})
            entry={'category':'capsule','model':'patchcore','config':{},'config_sha256':'abc'}
            with self.assertRaises(Inconsistent):r.fit(out,root,entry,{},root)
            entry['category']='cable';atomic_json(root/'manifest.json',{'changed':True})
            with self.assertRaises(Inconsistent):r.fit(out,root,entry,{},root)

    def test_initial_manifest_publication_window_recovers(self):
        from multicategory.scheduler import initialize
        from multicategory.state import seal
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);staging=root/'manifest.staging';staging.mkdir()
            atomic_json(staging/'manifest.json',{'schema':1,'frozen':'test'})
            seal(staging,{'kind':'frozen_task007_manifest'})
            result=initialize(root)
            self.assertEqual(result['frozen'],'test')
            self.assertTrue((root/'frozen').exists())
            self.assertTrue((root/'manifest-identity.json').exists())
            atomic_json(root/'manifest.json',{'tampered':True})
            with self.assertRaises(Inconsistent):initialize(root)

    def test_failure_classification_includes_device_errors(self):
        from multicategory.state import worker_failure_class
        self.assertEqual(worker_failure_class('RuntimeError','CUDA error: illegal memory access'),'SYSTEMIC')
        self.assertEqual(worker_failure_class('_LinAlgError','Covariance not positive definite'),'ISOLATED')
        self.assertEqual(worker_failure_class('UnclassifiedWorkerFailure','no failure record'),'SYSTEMIC')

    def test_mutable_status_reconciles_preserving_history(self):
        from multicategory.scheduler import reconcile_status
        with tempfile.TemporaryDirectory() as d:
            exp=Path(d);atomic_json(exp/'record.json',{'status':'COMPLETED'});atomic_json(exp/'status.json',{'status':'RUNNING','pid':123})
            reconcile_status(exp)
            self.assertEqual(json.loads((exp/'status.json').read_text())['status'],'COMPLETED')
            history=list(exp.glob('status-history-*.json'));self.assertEqual(len(history),1)
            self.assertEqual(json.loads(history[0].read_text())['pid'],123)
            reconcile_status(exp);self.assertEqual(len(list(exp.glob('status-history-*.json'))),1)

    def test_actual_ram_gate_stops_before_fit(self):
        from unittest.mock import patch,Mock
        from multicategory import runtime as r
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);exp=root/'experiments/cable/patchcore';exp.mkdir(parents=True);atomic_json(root/'manifest.json',{})
            snap={'gpu_free_total_bytes':[10*1024**3,10*1024**3],'ram_available_bytes':1}
            with patch.object(r.pc,'initialize',return_value={}),patch.object(r.pc,'memory',return_value={}),patch.object(r,'snapshot',return_value=snap),patch.object(r,'fit') as fitting:
                with self.assertRaises(MemoryError):r.execute_stages(root,{'category':'cable','model':'patchcore','config':{}},exp,{},'fit')
                fitting.assert_not_called()
