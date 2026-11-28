"""Single-frame CUDA service; no training, automatic downloads or CPU fallback."""
import os
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import importlib.metadata
import time
import numpy as np
from PIL import Image
import torch
from baseline.data import preprocess
from baseline import run as frozen
from inspection.registry import SOURCE, verified_category

MAX_PIXELS = 16_000_000


def validate_rgb(rgb):
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3
            or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1
            or rgb.shape[0]*rgb.shape[1] > MAX_PIXELS):
        raise ValueError('Expected nonempty HWC RGB uint8 frame, at most 16 million pixels')


def prepare(rgb):
    validate_rgb(rgb)
    return preprocess(Image.fromarray(rgb), 256)


def decode(path):
    """Decode one image without interpreting its filename, labels or masks."""
    with Image.open(path) as image:
        if image.format not in {'PNG', 'JPEG', 'BMP', 'TIFF'}:
            raise ValueError('Unsupported decoded image format')
        if image.width*image.height > MAX_PIXELS:
            raise ValueError('Image exceeds 16 million pixels')
        rgb = np.asarray(image.convert('RGB')).copy()
    validate_rgb(rgb)
    return rgb


def stage_times(stamps):
    a = np.asarray(stamps, dtype=float)
    if a.shape != (5,) or not np.isfinite(a).all() or (np.diff(a) < 0).any():
        raise ValueError('Invalid monotonic stage timestamps')
    names = ['preprocessing_ms', 'h2d_ms', 'model_ms', 'postprocessing_ms']
    return {**dict(zip(names, (np.diff(a)*1000).tolist())), 'processing_ms': float((a[-1]-a[0])*1000)}


def output_values(score, anomaly_map, thresholds):
    a = np.asarray(anomaly_map)
    if (not np.isfinite(score) or a.shape != (256, 256) or not np.isfinite(a).all()
            or any(not np.isfinite(thresholds[k]) for k in ['image', 'pixel'])):
        raise ValueError('Nonfinite or malformed prediction/threshold')
    return {'score': float(score), 'decision': 'ANOMALY' if score > thresholds['image'] else 'NORMAL',
            'anomaly_map': a, 'mask': a > thresholds['pixel']}


class InferenceError(RuntimeError):
    """Visible terminal model failure; caller must stop the replay."""


class InspectionService:
    def __init__(self, category='bottle'):
        self.identity = verified_category(category)
        self.model = None
        self.failed = False
        if importlib.metadata.version('anomalib') != '2.7.0':
            raise InferenceError('Anomalib version mismatch')
        if not torch.cuda.is_available() or '4050' not in torch.cuda.get_device_name(0):
            raise InferenceError('Required RTX 4050 CUDA unavailable; no CPU fallback')
        torch.set_num_threads(2)
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.fp32_precision = 'ieee'
        torch.backends.cudnn.conv.fp32_precision = 'ieee'
        try:
            # This constructs the backbone with weights=None, strictly loads the
            # hashed local V1 weights, then passes pre_trained=False to Anomalib.
            self.model = frozen.build_model(SOURCE, self.identity['config'])
            payload = torch.load(self.identity['checkpoint'], map_location='cpu', weights_only=True)
            state = payload.get('state', payload)
            if self.identity['category'] != 'bottle':
                meta = payload['metadata']
                if any(meta.get(k) != self.identity[v] for k, v in [
                        ('category', 'category'), ('manifest_sha256', 'manifest_sha256')]):
                    raise ValueError('Checkpoint owner metadata mismatch')
                import hashlib, json
                config_hash = hashlib.sha256(json.dumps(self.identity['config'], sort_keys=True).encode()).hexdigest()
                if meta['config_sha256'] != config_hash or meta['model'] != 'patchcore':
                    raise ValueError('Checkpoint numerical configuration mismatch')
            bank = state['memory_bank']
            if (bank.ndim != 2 or bank.shape[1] != 1536 or bank.shape[0] < 9
                    or bank.dtype != torch.float32 or not torch.isfinite(bank).all()):
                raise ValueError('Invalid checkpoint memory bank')
            self.model.memory_bank = bank.to('cuda:0')
            self.model.eval().requires_grad_(False)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        except Exception as error:
            self.close()
            raise InferenceError(f'Checkpoint/CUDA initialization failed: {error}') from error

    def predict(self, rgb):
        if self.model is None or self.failed:
            raise InferenceError('Service closed or failed')
        # Invalid input is recoverable for service callers; application stops visibly.
        validate_rgb(rgb)
        try:
            torch.cuda.synchronize()
            stamps = [time.perf_counter()]
            cpu = torch.from_numpy(prepare(rgb)).unsqueeze(0)
            stamps.append(time.perf_counter())
            x = cpu.to('cuda:0')
            torch.cuda.synchronize()
            stamps.append(time.perf_counter())
            batch = frozen.prediction(self.model, x, 256)
            torch.cuda.synchronize()
            stamps.append(time.perf_counter())
            score = float(batch.pred_score.item())
            a = batch.anomaly_map[0, 0].cpu().numpy().copy()
            result = output_values(score, a, self.identity['thresholds'])
            stamps.append(time.perf_counter())
            result['timing'] = stage_times(stamps)
            result['memory'] = frozen.memory()
            return result
        except Exception as error:
            self.failed = True
            raise InferenceError(f'Inference stopped; no fallback: {type(error).__name__}: {error}') from error

    def close(self):
        if getattr(self, '_cleanup_result', None) is not None:
            return self._cleanup_result
        self.model = None
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self._cleanup_result = {'ok':True, 'model_released':True}
        except Exception as error:
            self._cleanup_result = {'ok':False, 'model_released':True,
                                    'error':type(error).__name__+': '+str(error)}
        return self._cleanup_result

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
