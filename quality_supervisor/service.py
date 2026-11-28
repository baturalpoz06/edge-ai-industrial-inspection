"""Public three-state quality-first inspection API."""
from dataclasses import dataclass, field
import time
from typing import Callable

import numpy as np

from quality_supervisor.corruption import prepare512
from quality_supervisor.quality import measure_selected,risks,validate

SCHEMA_VERSION=1


@dataclass(frozen=True)
class RawPrediction:
    anomaly_score: float
    image_decision: str
    score_map: np.ndarray
    mask: np.ndarray
    timing_ms: dict = field(default_factory=dict)


@dataclass(frozen=True)
class InspectionResult:
    category: str
    operational_decision: str
    quality_status: str
    quality_score: float | None
    quality_threshold: float | None
    reason_codes: tuple
    quality_measurements: dict
    directional_risks: dict
    timing_ms: dict
    raw: RawPrediction | None

    def as_dict(self):
        """Serialize the dashboard-ready scalar contract; arrays stay accessible via raw."""
        return {'schema_version':SCHEMA_VERSION,'category':self.category,
                'raw_anomaly_score':None if self.raw is None else self.raw.anomaly_score,
                'raw_image_decision':None if self.raw is None else self.raw.image_decision,
                'operational_decision':self.operational_decision,'quality_status':self.quality_status,
                'quality_score':self.quality_score,'quality_threshold':self.quality_threshold,
                'reason_codes':list(self.reason_codes),'quality_measurements':self.quality_measurements,
                'directional_risks':self.directional_risks,'timing_ms':self.timing_ms,
                'segmentation_available':self.raw is not None,
                'recommended_action':'REACQUIRE_OR_MANUAL_REVIEW' if self.operational_decision=='UNRELIABLE' else None}


class QualitySupervisor:
    """Inspect one RGB frame. The predictor is invoked only after acceptance."""
    def __init__(self,category:str,profile:dict,threshold:float,predictor:Callable):
        self.category=category
        self.profile=profile
        self.threshold=float(threshold)
        self.predictor=predictor
        if not np.isfinite(self.threshold) or self.threshold<0 or not profile['indicators']:
            raise ValueError('Invalid frozen quality operating point')

    def inspect(self,rgb):
        start=time.perf_counter()
        try:
            validate(rgb)
        except ValueError:
            return InspectionResult(self.category,'UNRELIABLE','INVALID',None,self.threshold,
                                    ('INVALID_INPUT',),{},{},{'total_ms':1000*(time.perf_counter()-start)},None)
        try:
            resized=prepare512(rgb)
            values=measure_selected(resized,self.profile,prepared=True)
            measured=time.perf_counter()
            score,details=risks(values,self.profile)
        except (ValueError,FloatingPointError):
            return InspectionResult(self.category,'UNRELIABLE','INVALID',None,self.threshold,
                       ('QUALITY_MEASUREMENT_INVALID',),{},{},{'total_ms':1000*(time.perf_counter()-start)},None)
        rejection=score>self.threshold
        reasons=tuple(sorted(k for k,r in details.items() if r>self.threshold))
        decided=time.perf_counter()
        prediction=None if rejection else self.predictor(resized)
        if prediction is not None and prediction.image_decision not in ('NORMAL','ANOMALY'):
            raise ValueError('Frozen predictor returned invalid model decision')
        status='REJECTED' if rejection else 'ACCEPTED'
        operational='UNRELIABLE' if rejection else prediction.image_decision
        timing={'quality_features_ms':1000*(measured-start),'quality_decision_ms':1000*(decided-measured),
                'total_ms':1000*(time.perf_counter()-start)}
        if prediction is not None:
            timing.update(prediction.timing_ms)
        return InspectionResult(self.category,operational,status,score,self.threshold,
                                reasons,values,details,timing,prediction)
