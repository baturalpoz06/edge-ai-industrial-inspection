"""Checked frozen TASK 015 PatchCore 512 inference and integration factory."""
from contextlib import contextmanager
import time

from inspection.service import decode
import numpy as np
from PIL import Image

from baseline.data import preprocess
from dashboard.lease import BackendLease
from high_resolution_patchcore.evaluate import Runner
from high_resolution_patchcore.runtime import configure_cuda,torch
from multicategory.state import digest
from quality_supervisor.protocol import CATEGORIES,REF,ROOT,check,owner,read,sealed_file
from quality_supervisor.quality import validate
from quality_supervisor.service import QualitySupervisor,RawPrediction


class FrozenPatchCore512:
    def __init__(self,c):
        if c not in CATEGORIES:
            raise ValueError('Unknown product category')
        p=REF/'calibration'/f'{c}-512'
        self.thresholds=read(sealed_file(p,'result.json')[0])['thresholds']
        bank=REF/'fit'/f'{c}-512'
        sealed_file(bank,'memory-bank.pt')
        self.runner=Runner(c,512,read(REF/'protocol.json')['categories'][c])
        self.calls=0

    def predict(self,rgb):
        validate(rgb)
        torch.cuda.synchronize()
        start=time.perf_counter()
        cpu=torch.from_numpy(preprocess(Image.fromarray(rgb),512)).unsqueeze(0)
        p=time.perf_counter()
        x=cpu.cuda()
        torch.cuda.synchronize()
        transferred=time.perf_counter()
        out=self.runner.forward(x)
        common=self.runner.common(out)
        torch.cuda.synchronize()
        inferred=time.perf_counter()
        m=common[0,0].cpu().numpy().copy()
        score=float(out.pred_score.item())
        call='ANOMALY' if score>self.thresholds['image'] else 'NORMAL'
        mask=m>self.thresholds['common']
        if m.shape!=(256,256) or not np.isfinite(m).all() or not np.isfinite(score):
            raise ValueError('Frozen model returned invalid values')
        end=time.perf_counter()
        self.calls+=1
        return RawPrediction(score,call,m,mask,{'model_preprocess_ms':1000*(p-start),
              'h2d_ms':1000*(transferred-p),'patchcore_inference_ms':1000*(inferred-transferred),
              'model_output_ms':1000*(end-inferred),'model_total_ms':1000*(end-start)})

    def close(self):
        self.runner.__exit__(None,None,None)


def frozen_quality(c):
    g=read(ROOT/'calibration-gate.json')
    f=ROOT/'quality-freeze.json'
    assert g['quality_freeze_sha256']==digest(f)
    where=ROOT/'calibration'/c
    check(where,owner('calibrated-composite-quality',c))
    assert g['cutoff_receipts'][c]==digest(where/'receipt.json')
    return read(f)['profiles'][c],read(where/'result.json')['threshold']


@contextmanager
def open_inspector(category):
    """Open the deployed-shaped API locally with the existing RTX 4050 lease."""
    with BackendLease():
        configure_cuda()
        quality,threshold=frozen_quality(category)
        raw=FrozenPatchCore512(category)
        try:
            yield QualitySupervisor(category,quality,threshold,raw.predict)
        finally:
            raw.close()
