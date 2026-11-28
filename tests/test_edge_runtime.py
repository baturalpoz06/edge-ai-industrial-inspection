"""Scientific and interface contracts for the PatchCore 512 runtime."""

import numpy as np
import pytest

from edge_runtime import runtime
from edge_runtime.runtime import cached_search, classify, quality_diagnostic, torch


def test_strict_threshold_and_invalid_output():
    grid = np.zeros((256, 256), np.float32)
    grid[0, :3] = [0.5, 1.0, np.nextafter(np.float32(1), np.float32(2))]
    decision, mask = classify(2., grid, {'image': 2., 'common': 1.})
    assert decision == 'NORMAL'
    assert mask.dtype == np.bool_
    assert mask.sum() == 1 and mask[0, 2]
    assert classify(2.001, grid, {'image': 2., 'common': 1.})[0] == 'ANOMALY'
    grid[0, 0] = np.nan
    with pytest.raises(ValueError, match='prediction'):
        classify(2., grid, {'image': 2., 'common': 1.})


def test_cached_search_keeps_sqrt_ties_and_first_bank_index():
    bank = torch.tensor([[1000., 1000.], [1000., 1000.], [1000., 1001.], [0., 0.]])
    query = torch.tensor([[1000., 1000.], [1000., 1000.125], [0., 0.]]).repeat(350, 1)
    dist, index = cached_search(query, bank, bank.pow(2).sum(-1, keepdim=True))
    from anomalib.models.image.patchcore.torch_model import PatchcoreModel
    expected = [PatchcoreModel.euclidean_dist(part, bank).min(1) for part in query.split(1024)]
    assert torch.equal(dist, torch.cat([x.values for x in expected]))
    assert torch.equal(index, torch.cat([x.indices for x in expected]))
    assert dist[0].item() == 0 and index[0].item() == 0


def test_quality_probe_reports_rejection_as_advice(monkeypatch):
    monkeypatch.setattr(runtime, 'measure_selected', lambda *args, **kwargs: {'signal': 1.})
    monkeypatch.setattr(runtime, 'risks', lambda *args: (5., {'signal': 5.}))
    diagnostic = quality_diagnostic(np.zeros((12, 12, 3), dtype=np.uint8), {}, 2.)
    assert diagnostic['status'] == 'WOULD_REJECT'
    assert diagnostic['reason_codes'] == ['signal']


def test_unknown_backend_fails_before_cuda_initialization():
    with pytest.raises(ValueError, match='Unknown runtime backend'):
        with runtime.open_runtime('bottle', backend='onnx-cuda'):
            pass


def test_initialization_failure_reports_requested_backend(monkeypatch):
    from contextlib import nullcontext

    def configure():
        raise RuntimeError('CUDA unavailable')

    monkeypatch.setattr(runtime, 'configure_cuda', configure)
    monkeypatch.setattr(runtime, 'BackendLease', nullcontext)
    with pytest.raises(runtime.RuntimeInitializationError, match='pytorch-cuda-common.*CUDA unavailable'):
        with runtime.open_runtime('bottle', backend=runtime.COMMON):
            pass


def test_invalid_quality_measurement_is_visible(monkeypatch):
    def measure(*args, **kwargs):
        raise ValueError('invalid quality')

    monkeypatch.setattr(runtime, 'measure_selected', measure)
    result = quality_diagnostic(np.zeros((12, 12, 3), dtype=np.uint8), {}, 2.)
    assert result['status'] == 'INVALID'
    assert result['reason_codes'] == ['QUALITY_MEASUREMENT_INVALID']
