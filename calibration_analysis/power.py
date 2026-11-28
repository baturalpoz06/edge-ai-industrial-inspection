"""Prospective confidence/power examples from hypothesized rates, never observed tests."""
from pathlib import Path
import json
import time
import numpy as np
from scipy.stats import binom
from multicategory.state import atomic_json,digest,seal,inspect_stage,publish,Inconsistent
from calibration_analysis.statistics import count,probability,minimum_zero_error_n

SPEC={'target_error_rate':.05,'family_confidence':.95,'gate_count':30,'fixed_example_n':200,'hypothetical_error_rates':[.001,.005,.01,.02,.05],'powered_margin_error_rate':.01,'desired_family_pass_probability':.90,'search_max_n':5000,'scope':'both FPR and false-negative-rate gates; hypothetical true rates, not estimates from Task007; not a collection approval'}


def allowed_errors(n,target,delta):
    count(n);probability(target);probability(delta)
    k=int(binom.ppf(delta,n,target))
    if binom.cdf(k,n,target)>delta:k-=1
    return k


def family_power(n,rate,target=.05,delta=.05/30,gates=30):
    probability(rate);count(gates);k=allowed_errors(n,target,delta)
    individual=float(binom.cdf(k,n,rate)) if k>=0 else 0.
    return {'n':n,'max_errors':k,'hypothetical_error_rate':rate,'individual_gate_pass_probability':individual,'family_pass_lower_union_bound':max(0.,1-gates*(1-individual)),'family_pass_if_independent_equal_rate_gates':individual**gates,'assumptions':'iid Bernoulli trials within each gate at hypothetical fixed rate; union bound needs no cross-gate independence; product is illustrative only'}


def calculate(spec):
    delta=(1-spec['family_confidence'])/spec['gate_count'];target=spec['target_error_rate']
    examples=[family_power(spec['fixed_example_n'],r,target,delta,spec['gate_count']) for r in spec['hypothetical_error_rates']]
    found=None
    for n in range(minimum_zero_error_n(target,delta),spec['search_max_n']+1):
        row=family_power(n,spec['powered_margin_error_rate'],target,delta,spec['gate_count'])
        if row['family_pass_lower_union_bound']>=spec['desired_family_pass_probability']:found=row;break
    return {'status':'analytic prospective examples only; no new data or acceptance result','specification':spec,'error_per_gate':delta,'fixed_n_examples':examples,'first_n_meeting_power_example':found,'search_scope':'ascending enumeration through prespecified bound; first passing n, not a guarantee for other true rates','selection_scope':'sample-size illustration from proposed confidence/power margins, never threshold/model/method selection from original outcomes'}


def main(root=None):
    import fcntl
    from multicategory.state import durable_mkdir,sync_dir
    from calibration_analysis.power_storage import validate_power
    root=Path('outputs/task008') if root is None else Path(root)
    durable_mkdir(root)
    with (root/'power.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        p=root/'prospective-power';stage=root/'prospective-power.staging'
        if p.exists():
            validate_power(p,SPEC,Path(__file__),root)
            print('Reused validated published power appendix; no calculation');return
        if inspect_stage(stage) is not None:
            validate_power(stage,SPEC,Path(__file__),root);publish(stage,p)
            print('Recovered sealed power appendix; no calculation');return
        if stage.exists():
            stage.rename(root/f'prospective-power.incomplete-{time.time_ns()}');sync_dir(root)
        durable_mkdir(stage);atomic_json(stage/'specification.json',SPEC)
        start=time.perf_counter();result=calculate(SPEC);atomic_json(stage/'result.json',result)
        seal(stage,{'source_sha256':digest(__file__),'scope':'analytical fixed-specification power appendix; independent of calibration/test outcomes','seconds':time.perf_counter()-start})
        validate_power(stage,SPEC,Path(__file__),root);publish(stage,p)
        print(json.dumps(result,indent=2))


if __name__=='__main__':main()
