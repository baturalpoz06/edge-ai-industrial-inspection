"""Check saved numerical diagnostics without generating new resamples."""
from pathlib import Path
import json
import numpy as np
from multicategory.state import Inconsistent
from calibration_analysis.statistics import empirical,leave_one_out,summarize


def validate_normal(directory,input_record,config):
    r=json.loads((Path(directory)/'result.json').read_text());a=np.asarray(input_record['scores']);n=len(a)
    with np.load(Path(directory)/'distributions.npz',allow_pickle=False) as raw:
        if not np.array_equal(raw['calibration_scores'],a) or r['n']!=n or r['original_threshold']!=empirical(a,config['alpha']):raise Inconsistent('Saved normal input/threshold mismatch')
        b=raw['bootstrap_thresholds']
        if b.shape!=(config['bootstrap_replicates'],) or not np.isfinite(b).all() or not np.isin(b,a).all() or summarize(b)!=r['bootstrap']:raise Inconsistent('Bootstrap artifact mismatch')
        if not np.array_equal(raw['leave_one_out_thresholds'],leave_one_out(a,config['alpha'])):raise Inconsistent('LOO artifact mismatch')
        for kind in ['subset','nested']:
            permutations=raw[kind+'_permutations'];sizes=raw[kind+'_construction_sizes'];thresholds=raw[kind+'_thresholds'];false=raw[kind+'_false_alarms']
            if permutations.shape[1]!=n or not np.all(np.sort(permutations,axis=1)==np.arange(n)):raise Inconsistent('Invalid saved partition indices')
            held=int(raw['nested_assessment_n']) if kind=='nested' else None
            for j,k in enumerate(sizes):
                expected=np.quantile(a[permutations[:,:k]],1-config['alpha'],axis=1,method='higher')
                assessment=permutations[:,n-held:] if kind=='nested' else permutations[:,k:]
                if kind=='nested' and k>n-held:raise Inconsistent('Nested calibration/assessment overlap')
                count=(a[assessment]>expected[:,None]).sum(axis=1)
                if not np.array_equal(expected,thresholds[:,j]) or not np.array_equal(count,false[:,j]):raise Inconsistent('Saved diagnostic counts/thresholds mismatch')
    return {'passed':True,'scope':'raw input,bootstrap support/summary,LOO,subset/nested permutations and reconstructed thresholds/counts; no new resampling or model inference'}
