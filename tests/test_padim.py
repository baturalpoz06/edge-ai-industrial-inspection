"""Numerical and protocol contracts for the bounded PaDiM experiment."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from anomalib.models.components.stats import MultiVariateGaussian
from anomalib.models.image.padim.anomaly_map import AnomalyMapGenerator
from baseline.data import split_normals, assert_no_content_leakage
from baseline.metrics import binary_metrics, normal_threshold, threshold_metrics
from padim_baseline.core import checked_gaussian_fit, validate_splits, check_resources, save_statistics, load_statistics


class PadimTests(unittest.TestCase):
    def test_gaussian_known_covariance_and_regularization(self):
        x=torch.tensor([[0.,0.],[2.,0.],[0.,2.],[2.,2.]]).reshape(4,2,1,1)
        g=MultiVariateGaussian();checked_gaussian_fit(g,x,10**6)
        torch.testing.assert_close(g.mean,torch.ones(2,1))
        torch.testing.assert_close(g.inv_covariance[0],torch.eye(2)/(4/3+.01001))

    def test_singular_covariance_regularized(self):
        g=MultiVariateGaussian();checked_gaussian_fit(g,torch.ones(3,2,1,1),10**6)
        torch.testing.assert_close(g.inv_covariance[0],torch.eye(2)/.01001)

    def test_mahalanobis_known(self):
        x=torch.tensor([3.,4.]).reshape(1,2,1,1)
        d=AnomalyMapGenerator.compute_distance(x,[torch.zeros(2,1),torch.eye(2)[None]])
        self.assertEqual(d.item(),5.)

    def test_invalid_embeddings_and_budget(self):
        for x in [torch.ones(1,2,1,1),torch.full((3,2,1,1),float('nan'))]:
            with self.assertRaises(ValueError):checked_gaussian_fit(MultiVariateGaussian(),x,10**6)
        with self.assertRaises(MemoryError):checked_gaussian_fit(MultiVariateGaussian(),torch.ones(3,2,1,1),1)
        with self.assertRaises(MemoryError):check_resources(0,10**12,10**12)

    def test_split_integrity(self):
        names=[f'bottle/train/good/{i:03}.png' for i in range(209)]
        a,b=split_normals(names,42,.2);t=[f'bottle/test/good/{i}.png' for i in range(83)]
        validate_splits(a,b,t);self.assertEqual((len(a),len(b)),(168,41))
        self.assertEqual((a,b),split_normals(list(reversed(names)),42,.2))
        with self.assertRaises(ValueError):validate_splits(a,b,a[:1]+t[1:])
        with self.assertRaises(ValueError):assert_no_content_leakage([[a[0],b[0]]],a,b)

    def test_calibration_and_metrics(self):
        threshold=normal_threshold(np.arange(41),.95);self.assertEqual(threshold,38)
        m=threshold_metrics([0,0,1,1],[38,39,39,37],threshold)
        self.assertEqual(m['confusion_matrix'],[[1,1],[1,1]])
        self.assertEqual(m['recall'],.5);self.assertEqual(m['fpr'],.5)
        r=binary_metrics([0,1,0,1],[.1,.4,.35,.8]);self.assertEqual(r['auroc'],1.)
        self.assertEqual(binary_metrics([0,1],[1,1])['auroc'],.5)
        self.assertIsNone(binary_metrics([0],[1])['auroc'])
        with self.assertRaises(ValueError):normal_threshold([float('inf')],.95)

    def test_statistics_roundtrip_and_tampering(self):
        state={'idx':torch.tensor([1,0]),'mean':torch.ones(2,1),'inv_covariance':torch.eye(2)[None]}
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'statistics.pt';h=save_statistics(path,state)
            loaded=load_statistics(path,h)
            for k in state:torch.testing.assert_close(state[k],loaded[k],rtol=0,atol=0)
            path.write_bytes(b'changed')
            with self.assertRaises(ValueError):load_statistics(path,h)

    def test_prediction_matches_installed_shape(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from padim_baseline.run import prediction
        # Meta input permits the device contract to be tested with a stub below.
        x=Mock(shape=(1,3,256,256),dtype=torch.float32,device=SimpleNamespace(type='cuda'))
        from unittest.mock import patch
        batch=SimpleNamespace(pred_score=torch.ones(1,1),anomaly_map=torch.ones(1,1,256,256))
        with patch('padim_baseline.run.torch.isfinite',return_value=torch.tensor(True)):
            self.assertIs(prediction(lambda _:batch,x,256),batch)
            with self.assertRaises(ValueError):prediction(lambda _:SimpleNamespace(pred_score=torch.ones(1),anomaly_map=batch.anomaly_map),x,256)

    def test_seeded_statistics_repeat_exactly(self):
        states=[]
        for _ in range(2):
            torch.manual_seed(42)
            idx=torch.randperm(8)[:2]
            x=torch.randn(4,8,2,2)[:,idx]
            g=MultiVariateGaussian();checked_gaussian_fit(g,x,10**6)
            states.append((idx,g.mean,g.inv_covariance))
        for a,b in zip(*states):torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_missing_input_and_malformed_statistics(self):
        from baseline.data import load_image
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):load_image(Path(d),'missing.png',256)
            path=Path(d)/'bad.pt'
            state={'idx':torch.tensor([0,0]),'mean':torch.ones(2,1),'inv_covariance':torch.eye(2)[None]}
            h=save_statistics(path,state)
            with self.assertRaises(ValueError):load_statistics(path,h)
