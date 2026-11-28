"""Adapter from the dashboard worker to the verified Task 020 public runtime."""



class DashboardRuntime:
    def __init__(self, category, *, diagnostics=False):
        from edge_runtime.runtime import DEVICE, GRID, REFERENCE, SIZE, open_runtime, pc, torch

        self._context = open_runtime(category, backend=REFERENCE, diagnostics=diagnostics)
        self._runtime = self._context.__enter__()
        self._memory = pc.memory
        try:
            self.identity = {
                **vars(self._runtime.identity), 'input_size': SIZE, 'map_size': GRID,
                'initialization_stages_ms': dict(self._runtime.initialization_ms),
                'gpu_name': torch.cuda.get_device_name(DEVICE),
            }
            torch.cuda.reset_peak_memory_stats(DEVICE)
        except BaseException:
            self.close()
            raise

    def predict(self, rgb):
        result = self._runtime.inspect(rgb)
        return {
            'score': result.anomaly_score, 'decision': result.image_decision,
            'anomaly_map': result.score_map, 'mask': result.binary_mask,
            'image_threshold': result.image_threshold, 'pixel_threshold': result.pixel_threshold,
            'timing': {'runtime_inspection_ms': result.timing_ms['end_to_end_ms'], **result.timing_ms},
            'quality': result.quality, 'memory': self._memory(),
        }

    def close(self):
        self._context.__exit__(None, None, None)
        return {'ok': True, 'model_released': True}
