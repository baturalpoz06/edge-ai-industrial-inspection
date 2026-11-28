"""Known-array and dataset contracts independent of model quality."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from baseline.data import split_normals, preprocess, matching_mask
from baseline.metrics import binary_metrics, threshold_metrics, normal_threshold
from baseline.configuration import read_config, write_json


class CoreTests(unittest.TestCase):
    def test_disjoint_deterministic_split(self):
        names = [f'bottle/train/good/{i:03}.png' for i in range(10)]
        fit, calibration = split_normals(names, 42, .2)
        self.assertEqual((len(fit),len(calibration)),(8,2))
        self.assertEqual((fit,calibration),split_normals(names[::-1],42,.2))
        self.assertFalse(set(fit)&set(calibration))
        with self.assertRaises(ValueError):split_normals(names+names[:1],42,.2)
        with self.assertRaises(ValueError):split_normals(['bottle/test/good/000.png'],42,.2)

    def test_image_mask_pairing(self):
        self.assertEqual(matching_mask('bottle/test/crack/001.png'), 'bottle/ground_truth/crack/001_mask.png')
        self.assertIsNone(matching_mask('bottle/test/good/001.png'))
        with self.assertRaises(ValueError):matching_mask('bottle/train/good/001.png')

    def test_preprocessing_rgb_shape_and_normalization(self):
        image = Image.fromarray(np.full((7,9,3),[255,0,0],dtype=np.uint8))
        x = preprocess(image, 16)
        self.assertEqual(x.shape,(3,16,16))
        self.assertEqual(x.dtype,np.float32)
        np.testing.assert_array_equal(x,preprocess(image,16))
        np.testing.assert_allclose(x[:,0,0],[(1-.485)/.229,-.456/.224,-.406/.225],rtol=1e-6)

    def test_metrics_known_arrays_and_invalid(self):
        m=binary_metrics([0,0,1,1],[.1,.4,.35,.8])
        self.assertEqual(m['auroc'],.75)
        self.assertAlmostEqual(m['average_precision'],5/6)
        self.assertIsNone(binary_metrics([0,0],[.1,.2])['auroc'])
        for bad in [[np.nan,1],[np.inf,1]]:
            with self.assertRaises(ValueError):binary_metrics([0,1],bad)
        with self.assertRaises(ValueError):binary_metrics([0,2],[.1,.2])
        self.assertEqual(threshold_metrics([0,1],[.5,.8],.5)['confusion_matrix'],[[1,0],[0,1]])
        self.assertEqual(normal_threshold([1,2,3,4],.95),4)

    def test_json_config_and_nonfinite_rejection(self):
        config=read_config(Path('configs/task005.json'))
        self.assertEqual(config['seed'],42)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'result.json'
            write_json(p,{'value':None,'score':.5})
            self.assertIn('null',p.read_text())
            with self.assertRaises(ValueError):write_json(p,{'value':float('nan')})


class DatasetValidationTests(unittest.TestCase):
    def test_mask_resize_is_nearest_binary_and_matches_image_shape(self):
        from baseline.data import load_mask
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);folder=root/'bottle/ground_truth/crack';folder.mkdir(parents=True)
            Image.fromarray(np.array([[0,255],[0,0]],np.uint8)).save(folder/'001_mask.png')
            mask=load_mask(root,'bottle/test/crack/001.png',4)
            self.assertEqual(mask.shape,(4,4))
            self.assertEqual(mask.dtype,np.uint8)
            self.assertEqual(int(mask.sum()),4)
            self.assertEqual(set(np.unique(mask)),{0,1})
            np.testing.assert_array_equal(load_mask(root,'bottle/test/good/001.png',4),np.zeros((4,4),np.uint8))
            with self.assertRaises(FileNotFoundError):load_mask(root,'bottle/test/crack/002.png',4)

    def test_metric_denominators_and_one_class_are_explicit(self):
        self.assertIsNone(threshold_metrics([1,1],[1.,2.],0)['fpr'])
        self.assertIsNone(threshold_metrics([0,0],[1.,2.],0)['recall'])
        self.assertIsNone(binary_metrics([1,1],[1.,2.])['average_precision'])

    def test_mutated_input_is_rejected(self):
        from baseline.data import verify_inputs
        from baseline.configuration import sha256_file
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/'bottle/train/good/000.png';p.parent.mkdir(parents=True)
            p.write_bytes(b'original')
            records=[{'path':'bottle/train/good/000.png','sha256':sha256_file(p)}]
            verify_inputs(root,records,[records[0]['path']])
            p.write_bytes(b'changed')
            with self.assertRaises(ValueError):verify_inputs(root,records,[records[0]['path']])

    def test_unreviewed_backbone_configuration_rejected(self):
        import json
        config=read_config('configs/task005.json')
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'config.json'
            config['weights']='random'
            p.write_text(json.dumps(config))
            with self.assertRaises(ValueError):read_config(p)

    def test_decoded_duplicate_leakage_is_rejected(self):
        from baseline.data import assert_no_content_leakage
        with self.assertRaises(ValueError):
            assert_no_content_leakage([['a','b']],['a'],['b'])
        with self.assertRaises(ValueError):
            assert_no_content_leakage([],['a'],['a'])
        assert_no_content_leakage([['a','b']],['a','b'],['c'])
