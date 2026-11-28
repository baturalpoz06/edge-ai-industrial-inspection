import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import pytest
from multicategory.state import Inconsistent, atomic_json
from supersimple.report import matched_differences, optional_diagnostics, throughput


class SuperSimpleNetReportingTests(unittest.TestCase):
    def test_matched_differences_require_complete_cohort_for_macro(self):
        def row(category, iou):
            return {'category': category, 'iou': iou, 'pixel_ap': 0.5, 'fpr': 0.25, 'recall': 0.75}

        aggregates = {
            'supersimplenet': [row('bottle', 0.5), row('leather', 0.75)],
            'patchcore': [row('leather', 0.25), row('bottle', 0.25)],
        }
        result = matched_differences(aggregates, ['bottle', 'leather'])
        self.assertEqual(result['bottle']['iou'], 0.25)
        self.assertEqual(result['leather']['iou'], 0.5)
        self.assertEqual(result['Equal-category mean']['iou'], 0.375)
        aggregates['patchcore'].pop()
        self.assertEqual(set(matched_differences(aggregates, ['bottle', 'leather'])), {'leather'})

    def test_undefined_category_metric_is_preserved_in_matched_macro(self):
        before = {'category': 'bottle', 'iou': 0.25, 'pixel_ap': 0.5, 'fpr': 0.5, 'recall': 0.75}
        after = {**before, 'iou': None, 'fpr': 0.25}
        result = matched_differences({'supersimplenet': [after], 'patchcore': [before]}, ['bottle'])
        self.assertIsNone(result['bottle']['iou'])
        self.assertIsNone(result['Equal-category mean']['iou'])
        self.assertEqual(result['Equal-category mean']['fpr'], -0.25)

    def optional_inputs(self):
        thresholds = {'image': 0.5, 'pixel': 0.6}
        clean_rows = [
            {'path': 'bottle/test/good/0.png', 'label': 0, 'score': 0.5, 'positive_pixels': 1},
            {'path': 'bottle/test/broken_large/0.png', 'label': 1, 'score': 0.75, 'positive_pixels': 8},
        ]
        perturbed_rows = [
            {**clean_rows[0], 'score': 0.6, 'positive_pixels': 7},
            {**clean_rows[1], 'score': 0.5, 'positive_pixels': 2},
        ]
        clean = {'thresholds': thresholds, 'rows': clean_rows,
                 'metrics': {'threshold': {'fpr': 0.0, 'recall': 1.0}}}
        perturbed = {'thresholds': thresholds, 'rows': perturbed_rows,
                     'metrics': {'pixel': {'average_precision': 0.7}, 'pixel_micro': {'iou': 0.25, 'dice': 0.4}}}
        reference = {
            'rows': [{**row, 'eligible': True, 'valid_pixels': 65536} for row in clean_rows],
            'metrics': {
                'source_annotation_image': {
                    'threshold': {'fpr': 0.0, 'recall': 1.0}, 'ranking': {'auroc': 1.0}, 'decision_flip_rate': 0.0,
                    'predicted_normal_to_anomaly': 0, 'predicted_anomaly_to_normal': 0,
                },
                'matched_clean_image': {'threshold': {'fpr': 0.0, 'recall': 1.0}},
                'pixel_perturbed': {'average_precision': 0.6},
                'pixel_perturbed_confusion': {'iou': 0.5, 'dice': 2 / 3},
                'full_frame_positive_area_delta': {'mean': 4.0},
            },
        }
        return clean, perturbed, reference

    def test_optional_pairs_decisions_against_each_models_clean_predictions(self):
        result = optional_diagnostics(*self.optional_inputs())
        new = result['supersimplenet']
        old = result['patchcore']
        self.assertEqual((new['fpr_change'], new['recall_change'], new['decision_flip_rate']), (1, -1, 1))
        self.assertEqual((new['normal_to_anomaly'], new['anomaly_to_normal']), (1, 1))
        self.assertEqual((new['mean_area_change_pixels'], old['mean_area_change_pixels']), (0, 4))
        self.assertEqual((new['iou'], old['iou']), (0.25, 0.5))

    def test_optional_rejects_reference_order_and_pixel_support_changes(self):
        clean, perturbed, reference = self.optional_inputs()
        reference['rows'].reverse()
        with self.assertRaises(Inconsistent):
            optional_diagnostics(clean, perturbed, reference)
        reference['rows'].reverse()
        reference['rows'][0]['valid_pixels'] -= 1
        with self.assertRaises(Inconsistent):
            optional_diagnostics(clean, perturbed, reference)

    def test_throughput_uses_mean_end_to_end_latency_in_seconds(self):
        self.assertEqual(throughput({'end_to_end_ms': {'mean': 50.0, 'median': 42.0}}), 20.0)
        self.assertIsNone(throughput({'end_to_end_ms': {'mean': 0.0}}))

    @pytest.mark.historical
    def test_calibration_rejects_extra_aggregate_rows_and_sample_files(self):
        from docs.evidence.TASK_013.verify_saved_contracts import verify_calibration
        with TemporaryDirectory() as temp:
            path = Path(temp)
            sample = {'path': 'normal.png', 'score': .4}
            result = {'paths': ['normal.png'], 'scores': [sample],
                      'quantile': .95, 'method': 'higher', 'comparison': '>'}
            atomic_json(path/'result.json', result)
            atomic_json(path/'samples/00000.json', sample)
            self.assertEqual(verify_calibration(path, ['normal.png']), 1)
            atomic_json(path/'result.json', {**result, 'scores': [sample, sample]})
            with self.assertRaisesRegex(Inconsistent, 'Calibration count'):
                verify_calibration(path, ['normal.png'])
            atomic_json(path/'result.json', result)
            atomic_json(path/'samples/00001.json', sample)
            with self.assertRaisesRegex(Inconsistent, 'sample inventory'):
                verify_calibration(path, ['normal.png'])

    @pytest.mark.historical
    def test_prediction_rejects_out_of_range_map(self):
        from docs.evidence.TASK_013.verify_saved_contracts import verify_predictions
        with TemporaryDirectory() as temp:
            path = Path(temp)
            atomic_json(path/'result.json', {'paths': ['test.png'], 'rows': [{}]})
            sample = path/'samples/00000.npz'
            sample.parent.mkdir()
            np.savez(sample, score=np.float32(.5), map=np.array([[0, 1]], dtype=np.float32))
            self.assertEqual(verify_predictions(path, ['test.png']), 1)
            np.savez(sample, score=np.float32(.5), map=np.array([[0, 1.1]], dtype=np.float32))
            with self.assertRaisesRegex(Inconsistent, 'outside sigmoid range'):
                verify_predictions(path, ['test.png'])


if __name__ == '__main__':
    unittest.main()
