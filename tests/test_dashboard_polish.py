"""Evaluation presentation contracts on the frozen pixel grid."""

import io
import json

import numpy as np
from PIL import Image
import pytest

from dashboard.render import encode_frame, evaluate_masks
from tests import test_dashboard as fixtures
from tests import test_final_dashboard as integrated


def test_exact_confusion_and_colors():
    truth = np.zeros((256, 256), dtype=bool)
    prediction = truth.copy()
    truth[0, [0, 2, 3]] = True
    prediction[0, :2] = True
    metrics = evaluate_masks(truth, prediction)
    assert [metrics[k] for k in ('tp', 'fp', 'fn', 'tn')] == [1, 1, 2, 65532]
    assert [metrics[k] for k in ('iou', 'precision', 'recall', 'dice')] == [.25, .5, 1/3, .4]
    assert metrics['ground_truth_percent'] == 300 / 65536
    assert metrics['predicted_percent'] == 200 / 65536
    result = {'anomaly_map': prediction.astype(np.float32), 'mask': prediction, 'pixel_threshold': .5}
    assets = encode_frame(np.zeros((256, 256, 3), np.uint8), result, ground_truth=truth)
    errors = np.array(Image.open(io.BytesIO(assets['error-map.png'])))
    assert errors[0, :5].tolist() == [[0, 255, 0], [255, 0, 0], [0, 0, 255], [0, 0, 255], [0, 0, 0]]
    assert not errors[1:].any()


@pytest.mark.parametrize(('truth', 'prediction', 'want'), [
    (False, False, [None, None, None, None]),
    (False, True, [0., 0., None, 0.]),
    (True, False, [0., None, 0., 0.]),
])
def test_empty_mask_denominators(truth, prediction, want):
    metrics = evaluate_masks(np.full((256, 256), truth), np.full((256, 256), prediction))
    assert [metrics[k] for k in ('iou', 'precision', 'recall', 'dice')] == want


class TestPolishHTTP:
    setUp = fixtures.HTTPTests.setUp
    tearDown = fixtures.HTTPTests.tearDown
    request = fixtures.HTTPTests.request
    post = fixtures.HTTPTests.post
    upload = integrated.TestFinalHTTP.upload

    @pytest.fixture(autouse=True)
    def local_server(self):
        self.setUp()
        try:
            yield
        finally:
            self.tearDown()

    def test_upload_native_rgb_does_not_repeat_prediction(self):
        assert self.c.snapshot()['requested_fps'] == 5
        image = np.full((13, 23, 3), (21, 80, 191), np.uint8)
        stream = io.BytesIO()
        Image.fromarray(image).save(stream, 'PNG')
        status, _, body = self.upload(stream.getvalue())
        assert status == 200
        sid = json.loads(body)['session_id']
        state = fixtures.wait(self.c, lambda s: s['state'] == 'STOPPED')
        assert state['latest']['evaluation'] is None
        assert state['latest']['quality'] is None
        base = f'/api/frame/{sid}/1/'
        status, _, raw = self.request(base + 'source-rgb.png')
        assert status == 200
        np.testing.assert_array_equal(np.array(Image.open(io.BytesIO(raw))), image)
        assert self.request(base + 'error-map.png')[0] == 404
        assert self.c.snapshot()['frames'] == 1
