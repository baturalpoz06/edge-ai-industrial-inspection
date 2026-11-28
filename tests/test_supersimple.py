"""Focused contracts using synthetic fixtures; real-backbone CUDA gate is separate."""
import hashlib,json,tempfile,unittest
import pytest
from pathlib import Path
from unittest.mock import patch,Mock
import numpy as np
import torch
from supersimple import model
from supersimple.metrics import summary
from supersimple.evaluate import sample_payload,saved_sample
from supersimple.train import finite_state,load_payload,rolling
from multicategory.state import atomic_file,atomic_json,digest,seal,inspect_stage,Inconsistent


class ProtocolTests(unittest.TestCase):
    @pytest.mark.historical
    def test_frozen_scope_and_splits(self):
        p=json.loads(Path('supersimple/protocol.json').read_text());m=json.loads(Path('outputs/task007/manifest.json').read_text())
        self.assertEqual(p['categories'],['bottle','leather','carpet','screw']);self.assertEqual(p['epochs'],300)
        for c in p['categories']:
            a=m['experiments'][c+'/patchcore'];b=m['experiments'][c+'/padim']
            self.assertEqual(a['train'],b['train']);self.assertEqual(a['calibration'],b['calibration']);self.assertFalse(set(a['train'])&set(a['calibration']));self.assertTrue(all('/train/good/' in n for n in a['train']+a['calibration']))

    def test_backbone_is_strict_local_and_not_pretrained_request(self):
        fake=Mock();state={'weight':torch.ones(1)}
        with patch('timm.create_model',return_value=fake) as create,patch.object(model,'digest',return_value=model.WEIGHT_SHA),patch.object(model.torch,'load',return_value=state) as load:
            self.assertIs(model.backbone(),fake);create.assert_called_once_with(model.BACKBONE,pretrained=False);fake.load_state_dict.assert_called_once_with(state,strict=True);self.assertTrue(load.call_args.kwargs['weights_only'])
        with patch.object(model,'digest',return_value='wrong'):
            with self.assertRaises(ValueError):model.backbone()

    @pytest.mark.historical
    def test_actual_backbone_gate_evidence(self):
        r=json.loads(Path('outputs/task013/backbone-compatibility.json').read_text())
        self.assertTrue(r['strict_full_state_load']);self.assertEqual(r['device'],'cuda:0');self.assertEqual(r['backbone_sha256'],model.WEIGHT_SHA);self.assertEqual(r['full_logit_max_abs_difference'],0);self.assertEqual(max(r['feature_max_abs_differences'].values()),0)

    def test_optimizer_and_epoch_schedule(self):
        toy=Mock();toy.model.adaptor=torch.nn.Linear(2,2);toy.model.segdec=torch.nn.Linear(2,1);opt,s=model.optimizer(toy)
        self.assertEqual([g['lr'] for g in opt.param_groups],[1e-4,2e-4]);self.assertEqual([g['weight_decay'] for g in opt.param_groups],[.01,1e-5])
        for epoch in range(1,301):
            opt.step();s.step()
            expected=.4**(int(epoch>=240)+int(epoch>=270));self.assertAlmostEqual(opt.param_groups[0]['lr'],1e-4*expected)


class MetricTests(unittest.TestCase):
    def test_native_iou_dice_ranks_and_false_alarms(self):
        paths=['bottle/test/good/000.png','bottle/test/defect/000.png'];g=np.zeros((2,256,256),np.uint8);g[1,0,0]=1;a=np.zeros(g.shape,np.float32);a[0,0,0]=.8;a[1,0,:2]=.9
        r=summary(paths,[.8,.9],a,g,{'image':.5,'pixel':.5})
        self.assertEqual(r['threshold']['confusion_matrix'],[[0,1],[0,1]]);self.assertEqual(r['threshold']['precision'],.5);self.assertAlmostEqual(r['pixel_micro']['iou'],1/3);self.assertEqual(r['pixel_micro']['dice'],.5);self.assertEqual(r['anomaly_mean_iou']['mean'],.5);self.assertEqual(r['normal_mean_positive_area']['mean'],1);self.assertEqual(r['image']['auroc'],1)

    def test_strict_threshold_and_empty_unions(self):
        paths=['bottle/test/good/000.png','bottle/test/defect/000.png'];g=np.zeros((2,256,256),np.uint8);g[1,0,0]=1;a=np.zeros(g.shape,np.float32)
        r=summary(paths,[.5,.5],a,g,{'image':.5,'pixel':0})
        self.assertEqual(r['threshold']['confusion_matrix'],[[1,0],[1,0]]);self.assertIsNone(r['threshold']['precision']);self.assertEqual(r['all_defined_image_mean_iou']['n'],1);self.assertEqual(r['image']['auroc'],.5);self.assertEqual(r['image']['average_precision'],.5)

    def test_invalid_map_gt_and_numerical_values(self):
        g=np.zeros((1,256,256),np.uint8);a=np.zeros(g.shape,np.float32)
        with self.assertRaises(ValueError):summary(['bottle/test/defect/000.png'],[0.],a,g,{'image':0,'pixel':0})
        a[0,0,0]=np.nan
        with self.assertRaises(ValueError):summary(['bottle/test/good/000.png'],[0.],a,g,{'image':0,'pixel':0})


class CheckpointTests(unittest.TestCase):
    @staticmethod
    def model_state():
        return {k:torch.ones(1) for k in ['adaptor.projection.weight','segdec.seg_head.weight','segdec.cls_conv.weight','segdec.cls_fc.weight','feature_extractor.weight']}

    @staticmethod
    def payload_fixture(owner):
        from supersimple.train import tensor_hash,rng_state
        names=['adaptor.projection.weight','segdec.seg_head.weight','segdec.cls_conv.weight','segdec.cls_fc.weight'];keys=['adaptor','segmentation','classification_conv','classification_fc'];parameters=[torch.nn.Parameter(torch.zeros(1)) for _ in names]
        opt=torch.optim.AdamW([{'params':parameters[:1],'lr':1e-4},{'params':parameters[1:],'lr':2e-4,'weight_decay':1e-5}]);scheduler=torch.optim.lr_scheduler.MultiStepLR(opt,[240,270],gamma=.4)
        for _ in range(2):opt.zero_grad();sum((p-1).square().sum() for p in parameters).backward();opt.step()
        scheduler.step();state={n:p.detach().clone() for n,p in zip(names,parameters)};state['feature_extractor.weight']=torch.ones(1)
        with patch('torch.cuda.get_rng_state_all',return_value=[torch.zeros(16,dtype=torch.uint8)]):rng=rng_state()
        feature_hash=tensor_hash({'weight':state['feature_extractor.weight']});layout={'state_layout':{k:{'shape':list(v.shape),'dtype':str(v.dtype)} for k,v in state.items()},'frozen_feature_sha256':feature_hash,'probe_parameters':dict(zip(keys,names)),'initial_probes':{k:[0.] for k in keys},'optimizer_parameter_names':[names[:1],names[1:]]}
        m={'model_layout':layout,'categories':{'bottle':{'train':['a','b','c','d']}},'batch_size':2}
        p={'schema':1,'owner':owner,'epoch':1,'updates':2,'history':[{'epoch':1,'updates':2,'cumulative_updates':2}],'model':state,'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),'rng':rng,'initial_probes':{k:torch.zeros(1) for k in keys},'initial_backbone_sha256':feature_hash,'gradient_max':{k:2. for k in keys},'training_seconds':1.}
        return p,m

    def test_complete_components_and_finite_state(self):
        state=self.model_state();finite_state(state);state.pop('segdec.cls_fc.weight')
        with self.assertRaises(Inconsistent):finite_state(state)
        state=self.model_state();state['adaptor.projection.weight']=torch.tensor([float('inf')])
        with self.assertRaises(Inconsistent):finite_state(state)

    def test_weights_only_owner_and_trained_epoch(self):
        owner={'category':'bottle','stage':'train','manifest_sha256':'test'}
        with tempfile.TemporaryDirectory() as t,patch('supersimple.train.owner',return_value=owner):
            path=Path(t)/'model.pt';payload,m=self.payload_fixture(owner);(Path(t)/'manifest.json').write_text(json.dumps(m));torch.save(payload,path)
            with patch('supersimple.train.ROOT',Path(t)):
                self.assertEqual(load_payload(path,'bottle')['updates'],2)
                with self.assertRaises(Inconsistent):load_payload(path,'bottle',final=True)
                payload['model']['feature_extractor.weight'].add_(1);torch.save(payload,path)
                with self.assertRaises(Inconsistent):load_payload(path,'bottle')
                payload['model']['feature_extractor.weight'].sub_(1)
                payload.pop('optimizer');torch.save(payload,path)
                with self.assertRaises(Inconsistent):load_payload(path,'bottle')

    def test_adopt_sealed_epoch_without_retraining_and_reject_corruption(self):
        owner={'category':'bottle','stage':'train','manifest_sha256':'test'}
        with tempfile.TemporaryDirectory() as t,patch('supersimple.train.owner',return_value=owner):
            work=Path(t);p=work/'epoch-0001.pt';payload,m=self.payload_fixture(owner);(work/'manifest.json').write_text(json.dumps(m));torch.save(payload,p)
            with patch('supersimple.train.ROOT',work):
                atomic_json(p.with_suffix('.json'),{'owner':owner,'epoch':1,'file':p.name,'sha256':digest(p),'parent_sha256':None});out,q=rolling(work,'bottle');self.assertEqual(out['updates'],2);self.assertEqual(json.loads((work/'checkpoint.json').read_text())['epoch'],1)
                p.write_bytes(b'corrupt')
                with self.assertRaises(Inconsistent):rolling(work,'bottle')

    def test_atomic_failure_keeps_last_success(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'checkpoint';p.write_bytes(b'prior')
            def fail(f):f.write(b'incomplete');raise RuntimeError('interrupted')
            with self.assertRaises(RuntimeError):atomic_file(p,fail)
            self.assertEqual(p.read_bytes(),b'prior')

    def test_prediction_commit_binds_score_map_mask_and_identity(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'sample.npz';meta={'path':'fixture','model_sha256':'trained'};a=np.zeros((256,256),np.float32);g=np.zeros(a.shape,np.uint8);s=.4
            def save(score):np.savez_compressed(p,metadata=json.dumps(meta),map=a,gt=g,score=score,payload_hash=sample_payload(meta,s,a,g))
            save(s);self.assertEqual(saved_sample(p,meta)[0],s);save(.7)
            with self.assertRaises(Inconsistent):saved_sample(p,meta)

    def test_published_stage_inventory_detects_tamper(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);(p/'data').write_bytes(b'success');seal(p,{'kind':'fixture'});self.assertIsNotNone(inspect_stage(p));(p/'data').write_bytes(b'bad')
            with self.assertRaises(Inconsistent):inspect_stage(p)

    @pytest.mark.historical
    def test_resource_exhaustion_blocks_without_inference(self):
        from supersimple.state import resource
        with patch('supersimple.state.tree_bytes',return_value=9*1024**3):
            with self.assertRaises(MemoryError):resource(False)

    def test_calibration_row_hash_rejects_score_mutation(self):
        from supersimple.evaluate import calibration_hash,validate_calibration_row
        identity={'path':'normal','model_sha256':'frozen'};row={**identity,'score':.3,'pixel_max':.4};row['payload_sha256']=calibration_hash(row);validate_calibration_row(row,identity);row['score']=.8
        with self.assertRaises(Inconsistent):validate_calibration_row(row,identity)

    def test_optimizer_scheduler_rng_resume_equivalence(self):
        import random
        from supersimple.train import restore_rng
        payload,m=self.payload_fixture({'category':'bottle','stage':'train','manifest_sha256':'fixture'})
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/'full.pt';torch.save(payload,path);saved=torch.load(path,map_location='cpu',weights_only=True)
            results=[]
            for copy in [payload,saved]:
                names=sum(m['model_layout']['optimizer_parameter_names'],[]);parameters=[torch.nn.Parameter(copy['model'][n].clone()) for n in names]
                opt=torch.optim.AdamW([{'params':parameters[:1],'lr':1e-4},{'params':parameters[1:],'lr':2e-4,'weight_decay':1e-5}]);scheduler=torch.optim.lr_scheduler.MultiStepLR(opt,[240,270],gamma=.4);opt.load_state_dict(__import__('copy').deepcopy(copy['optimizer']));scheduler.load_state_dict(copy['scheduler'])
                with patch('torch.cuda.set_rng_state_all'):restore_rng(copy['rng'])
                draws=(random.random(),np.random.random(),torch.rand(1));opt.zero_grad();sum((p-draws[2]).square().sum() for p in parameters).backward();opt.step();results.append((draws,[p.detach().clone() for p in parameters],scheduler.state_dict()))
            self.assertEqual(results[0][0][:2],results[1][0][:2]);torch.testing.assert_close(results[0][0][2],results[1][0][2],rtol=0,atol=0)
            for a,b in zip(results[0][1],results[1][1]):torch.testing.assert_close(a,b,rtol=0,atol=0)
            self.assertEqual(results[0][2],results[1][2])

    def test_common_benchmark_stage_clock(self):
        from supersimple.benchmark import timing_from_stamps
        t=timing_from_stamps([0.,.001,.003,.006,.010,.015]);self.assertAlmostEqual(t['model_ms'],4.);self.assertAlmostEqual(t['processing_ms'],14.);self.assertAlmostEqual(t['end_to_end_ms'],15.)
        with self.assertRaises(ValueError):timing_from_stamps([0.,1.,2.,1.,4.,5.])

    def test_balanced_benchmark_identity_and_sequence_contract(self):
        import supersimple.benchmark as bench
        own={'category':'bottle','stage':'benchmark','manifest_sha256':'fixture'};names=[str(i) for i in range(10)];m={'categories':{'bottle':{'train':names}}};order=['supersimplenet','patchcore','patchcore','supersimplenet'];times=bench.timing_from_stamps([0.,.001,.003,.006,.010,.015])
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);task=root/'historical';stage=root/'result';stage.mkdir();identities={'supersimplenet':'new-model','patchcore':'old-model'};thresholds={'image':.3,'pixel':.4}
            for p in [root/'categories/bottle/train/result.json',task/'experiments/bottle/patchcore/fit/result.json']:
                p.parent.mkdir(parents=True);p.write_text(json.dumps({'model_sha256':'old-model' if p.is_relative_to(task) else 'new-model'}))
            for p in [root/'categories/bottle/calibration/result.json',task/'experiments/bottle/patchcore/calibration/result.json']:
                p.parent.mkdir(parents=True);p.write_text(json.dumps({'thresholds':thresholds}))
            blocks=[];samples=[]
            for number,kind in enumerate(order):
                rows=[{'block':number,'index':i,'model':kind,'path':names[i%10],'timing':times.copy()} for i in range(50)];samples+=rows;blocks.append({'session':'paired','block':number,'model':kind,'model_identity':{'checkpoint_sha256':identities[kind],'thresholds':thresholds},'samples':rows})
            stats={k:{key:{'mean':float(np.mean([times[key]]*100)),'median':float(times[key]),'p95':float(times[key])} for key in times} for k in identities};result={'owner':own,'order':order,'session':'paired','paths':names,'blocks':blocks,'samples':samples,'summary':stats}
            p=stage/'result.json';p.write_text(json.dumps(result))
            with patch.object(bench,'ROOT',root),patch.object(bench,'TASK',task),patch.object(bench,'owner',return_value=own):
                bench.validate_benchmark(m,'bottle',stage);result['blocks'][0]['samples'][0]['path']='different';p.write_text(json.dumps(result))
                with self.assertRaises(Inconsistent):bench.validate_benchmark(m,'bottle',stage)

    def test_partial_evaluation_promotes_and_reuses_without_inference(self):
        import supersimple.evaluate as ev
        import supersimple.state as st
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);source=root/'store';name='bottle/test/good/fixture.png';image=source/'dataset'/name;image.parent.mkdir(parents=True);image.write_bytes(b'synthetic source identity')
            (root/'manifest.json').write_text('{}');cal=root/'categories/bottle/calibration';cal.mkdir(parents=True);(cal/'result.json').write_text(json.dumps({'thresholds':{'image':.5,'pixel':.5},'model_sha256':'fixture'}))
            m={'categories':{'bottle':{'test':[name]}},'inputs':{str(image):digest(image)}};a=np.zeros((256,256),np.float32);g=np.zeros(a.shape,np.uint8)
            with patch.object(ev,'ROOT',root),patch.object(st,'ROOT',root),patch.object(ev,'SOURCE',source),patch.object(ev,'resource'),patch.object(ev,'load_mask',return_value=g),patch.object(ev,'Service') as service:
                service.return_value.model_sha256='fixture';service.return_value.predict.side_effect=AssertionError('completed sample reinferred')
                own=st.owner('bottle','evaluation');meta={**own,'path':name,'image_sha256':digest(image),'model_sha256':'fixture'};stage=root/'categories/bottle/evaluation.staging';p=stage/'samples/00000.npz';p.parent.mkdir(parents=True)
                np.savez_compressed(p,metadata=json.dumps(meta),score=.2,map=a,gt=g,payload_hash=sample_payload(meta,.2,a,g))
                self.assertTrue(ev.evaluate(m,'bottle'));service.return_value.predict.assert_not_called();self.assertFalse(ev.evaluate(m,'bottle'));service.assert_called_once()
                result=root/'categories/bottle/evaluation/result.json';data=json.loads(result.read_text());data['metrics']['pixel_fpr']=.9;result.write_text(json.dumps(data));seal(result.parent,own)
                with self.assertRaises(Inconsistent):ev.evaluate(m,'bottle')
                final=root/'categories/bottle/evaluation/samples/00000.npz';final.write_bytes(b'bad')
                with self.assertRaises(Inconsistent):ev.evaluate(m,'bottle')

    @pytest.mark.historical
    def test_prior_artifact_preservation_contract(self):
        p=json.loads(Path('outputs/task013/preservation.json').read_text())['sha256'];self.assertGreater(len(p),6000)
        for name in ['docs/TASK_012_ROBUSTNESS_STRESS_TEST.md','.git/info/exclude','robustness/protocol.json']:
            key=str(Path(name).resolve()) if str(Path(name).resolve()) in p else name
            self.assertEqual(digest(name),p[key])


class InstalledModelFixtureTests(unittest.TestCase):
    def test_component_updates_and_safe_reload_with_synthetic_tiny_backbone(self):
        class TinyBackbone(torch.nn.Module):
            def __init__(self):
                super().__init__();self.layer2=torch.nn.Conv2d(3,4,1,stride=16);self.layer3=torch.nn.Conv2d(4,4,1,stride=2)
            def forward(self,x):return self.layer3(self.layer2(x))
        torch.set_num_threads(2);torch.manual_seed(42)
        # Synthetic fixture only; no MVTec image or production backbone is used.
        with patch.object(model,'backbone',side_effect=TinyBackbone),patch('torch.cuda.is_available',return_value=False):
            m=model.build();model.training_mode(m);opt,scheduler=model.optimizer(m);x=torch.randn(2,3,256,256)
            groups=[m.model.adaptor,m.model.segdec.seg_head,m.model.segdec.cls_conv,m.model.segdec.cls_fc]
            before=[next(g.parameters()).detach().clone() for g in groups]
            opt.zero_grad();loss,parts,meta=model.loss_components(m,x);self.assertEqual(meta['synthetic_batch'],4);self.assertTrue(torch.isfinite(loss));loss.backward()
            self.assertTrue(all(any(p.grad is not None and torch.any(p.grad!=0) for p in g.parameters()) for g in groups));opt.step()
            self.assertTrue(all(torch.any(next(g.parameters()).detach()!=b) for g,b in zip(groups,before)))
            self.assertTrue(all(not p.requires_grad for p in m.model.feature_extractor.parameters()))
            m.eval()
            with torch.inference_mode():a=m.model(x[:1])
            self.assertEqual(a.anomaly_map.shape,(1,1,256,256));self.assertEqual(a.pred_score.shape,(1,));self.assertTrue(torch.all((a.anomaly_map>=0)&(a.anomaly_map<=1)))
            with tempfile.TemporaryDirectory() as t:
                p=Path(t)/'fixture.pt';torch.save(m.model.state_dict(),p);n=model.build();n.model.load_state_dict(torch.load(p,map_location='cpu',weights_only=True),strict=True);n.eval()
                with torch.inference_mode():b=n.model(x[:1])
                torch.testing.assert_close(a.pred_score,b.pred_score,rtol=0,atol=0);torch.testing.assert_close(a.anomaly_map,b.anomaly_map,rtol=0,atol=0)


if __name__=='__main__':unittest.main()
