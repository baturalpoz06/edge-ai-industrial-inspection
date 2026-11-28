"""Lossless, common-grid inspection assets using the Task 011 exact mask renderer."""

import io
import cv2
import numpy as np
from inspection.localization import views
from spatial_diagnosis.metrics import mask_metrics


def png(image):
    ok, encoded = cv2.imencode('.png', image)
    if not ok:
        raise RuntimeError('PNG encoding failed')
    return encoded.tobytes()


def evaluate_masks(ground_truth, prediction):
    if any(mask.shape != (256, 256) or mask.dtype != np.bool_
           for mask in (ground_truth, prediction)):
        raise ValueError('Expected boolean masks on the common grid')
    metrics = mask_metrics(ground_truth, prediction)
    for label in ('ground_truth', 'predicted'):
        metrics[label + '_percent'] = 100 * metrics[label + '_pixels'] / ground_truth.size
    return metrics


def error_map(ground_truth, prediction):
    """Encode exact mask combinations as a lossless BGR raster."""
    colors = np.array([[0, 0, 0], [0, 0, 255], [255, 0, 0], [0, 255, 0]], dtype=np.uint8)
    return colors[2 * ground_truth.astype(np.uint8) + prediction]


def encode_frame(rgb, result, identity=None, _processing_fps=None, _name=None, *, ground_truth=None):
    # The optional identity argument preserves the earlier renderer call contract.
    cutoff = result['pixel_threshold'] if 'pixel_threshold' in result else identity['thresholds']['pixel']
    visual = views(rgb, result['anomaly_map'], cutoff, result['mask'])
    assets = {f'{name}.png': png(visual[key]) for name, key in
              [('original', 'original'), ('heatmap', 'heatmap'), ('overlay', 'overlay'), ('mask', 'binary')]}
    with io.BytesIO() as memory:
        np.save(memory, result['anomaly_map'], allow_pickle=False)
        assets['map.npy'] = memory.getvalue()
    if ground_truth is not None:
        if ground_truth.shape != (256, 256) or ground_truth.dtype != np.bool_:
            raise ValueError('Expected boolean ground truth on the common grid')
        assets['ground-truth.png'] = png(ground_truth.astype(np.uint8) * 255)
        assets['error-map.png'] = png(error_map(ground_truth, visual['mask']))
    return assets
