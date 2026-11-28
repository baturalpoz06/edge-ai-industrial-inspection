"""Pure normal-score diagnostics and finite-sample binomial/order-statistic formulas."""
from fractions import Fraction
from decimal import Decimal,localcontext,ROUND_CEILING
import hashlib
import math
import numpy as np
from scipy.stats import beta
from baseline.metrics import normal_threshold


def scores(values):
    a=np.asarray(values,dtype=np.float64)
    if a.ndim!=1 or not a.size or not np.isfinite(a).all():raise ValueError('Expected nonempty finite one-dimensional scores')
    return a


def probability(p):
    if not 0<p<1 or not math.isfinite(p):raise ValueError('Probability must be strictly between zero and one')


def count(n):
    if isinstance(n,bool) or not isinstance(n,(int,np.integer)) or n<1:raise ValueError('Positive integer count required')


def empirical(values,alpha=.05):
    probability(alpha)
    return normal_threshold(scores(values),1-alpha)


def ceil_fraction(value):return -(-value.numerator//value.denominator)


def order_tail(n,k,confidence=.95):
    count(n);probability(confidence)
    if not 1<=k<=n:raise ValueError('Invalid order statistic rank')
    return {'rank_1based':k,'continuous_iid_marginal_exceedance':(n+1-k)/(n+1),'one_sided_tail_upper':float(beta.ppf(confidence,n+1-k,k)),'confidence':confidence,'assumptions':'iid same-distribution normals and fixed independent model; Beta identity exact for continuous scores, ties/strict > conservative'}


def conformal(values,alpha=.05):
    a=np.sort(scores(values));probability(alpha);n=len(a)
    k=ceil_fraction((n+1)*(1-Fraction(str(alpha))))
    return {'n':n,'rank_1based':k,'finite':k<=n,'threshold':float(a[k-1]) if k<=n else None,'infinite_sentinel':k>n,'marginal_bound':(n+1-k)/(n+1) if k<=n else 0.,'alpha':alpha,'reason':None if k<=n else 'Required rank n+1: +infinity gives no alarms, no nontrivial finite distribution-free threshold at requested level','assumptions':'calibration and new score exchangeable conditional on fixed model within category; strict > makes ties conservative; no distribution-shift protection'}


def tolerance(values,alpha=.05,confidence=.95):
    a=np.sort(scores(values));probability(alpha);probability(confidence);n=len(a)
    ranks=np.arange(1,n+1);bounds=beta.ppf(confidence,n+1-ranks,ranks)
    valid=np.flatnonzero(bounds<=alpha)
    k=int(valid[0]+1) if len(valid) else None
    return {'n':n,'finite':k is not None,'rank_1based':k,'threshold':float(a[k-1]) if k is not None else None,'one_sided_tail_upper':float(bounds[k-1]) if k else None,'maximum_order_statistic_tail_upper':float(bounds[-1]),'alpha':alpha,'confidence':confidence,'reason':None if k else 'No observed finite order statistic supports this tail-confidence target; +infinity is trivial, not a usable replacement'}


def trials(k,n):
    count(n)
    if isinstance(k,bool) or not isinstance(k,(int,np.integer)) or not 0<=k<=n:raise ValueError('Invalid success/trial counts')


def one_sided_bounds(k,n,delta=.05):
    trials(k,n);probability(delta)
    return [0. if k==0 else float(beta.ppf(delta,k,n-k+1)),1. if k==n else float(beta.ppf(1-delta,k+1,n-k))]


def binomial_interval(k,n,confidence=.95):
    probability(confidence)
    return one_sided_bounds(k,n,(1-confidence)/2)


def minimum_zero_error_n(target,delta):
    probability(target);probability(delta)
    with localcontext() as ctx:
        ctx.prec=max(60,int(-math.log10(target))+40,int(-math.log10(delta))+40)
        log_tail=(Decimal(1)-Decimal(str(target))).ln();log_error=Decimal(str(delta)).ln()
        n=int((log_error/log_tail).to_integral_value(rounding=ROUND_CEILING))
        while Decimal(n)*log_tail>log_error:n+=1
        while n>1 and Decimal(n-1)*log_tail<=log_error:n-=1
        return n


def stream(seed,category,component):
    key=int(hashlib.sha256(f'{seed}:{category}:{component}'.encode()).hexdigest()[:16],16)
    return np.random.Generator(np.random.PCG64(key))


def bootstrap(values,replicates,rng,alpha=.05):
    a=scores(values);count(replicates);probability(alpha)
    indices=rng.integers(0,len(a),size=(replicates,len(a)))
    return np.quantile(a[indices],1-alpha,axis=1,method='higher')


def leave_one_out(values,alpha=.05):
    a=scores(values)
    if len(a)<2:return None
    return np.asarray([empirical(np.delete(a,i),alpha) for i in range(len(a))])


def subsets(values,replicates,fractions,rng,alpha=.05):
    a=scores(values);n=len(a);count(replicates)
    if n<3:raise ValueError('At least three normals required for subset diagnostics')
    if any(not 0<f<=1 for f in fractions):raise ValueError('Invalid subset fraction')
    permutations=np.stack([rng.permutation(n) for _ in range(replicates)])
    sizes=[max(2,math.floor(f*n)) for f in fractions]
    thresholds=np.stack([np.quantile(a[permutations[:,:k]],1-alpha,axis=1,method='higher') for k in sizes],axis=1)
    false=np.stack([(a[permutations[:,k:]]>thresholds[:,j,None]).sum(axis=1) if k<n else np.zeros(replicates,dtype=int) for j,k in enumerate(sizes)],axis=1)
    return {'permutations':permutations,'construction_sizes':np.array(sizes),'assessment_sizes':np.array([n-k for k in sizes]),'thresholds':thresholds,'false_alarms':false}


def nested(values,replicates,fractions,assessment_fraction,rng,alpha=.05):
    a=scores(values);n=len(a);count(replicates);probability(assessment_fraction)
    held=max(2,math.floor(assessment_fraction*n));pool=n-held
    if pool<2 or any(not 0<f<=1 for f in fractions):raise ValueError('Insufficient nested split or invalid fractions')
    permutations=np.stack([rng.permutation(n) for _ in range(replicates)])
    sizes=[max(2,math.floor(f*pool)) for f in fractions]
    thresholds=np.stack([np.quantile(a[permutations[:,:k]],1-alpha,axis=1,method='higher') for k in sizes],axis=1)
    false=np.stack([(a[permutations[:,pool:]]>thresholds[:,j,None]).sum(axis=1) for j in range(len(sizes))],axis=1)
    return {'permutations':permutations,'construction_sizes':np.array(sizes),'thresholds':thresholds,'false_alarms':false,'assessment_n':held,'pool_n':pool}


def summarize(values):
    a=scores(values)
    return {'min':float(a.min()),'p025':float(np.quantile(a,.025)),'median':float(np.median(a)),'p975':float(np.quantile(a,.975)),'max':float(a.max()),'std_ddof1':float(a.std(ddof=1)) if len(a)>1 else None}


def diagnostic(values,config,category):
    a=scores(values);n=len(a);alpha=config['alpha'];t=empirical(a,alpha)
    boot=bootstrap(a,config['bootstrap_replicates'],stream(config['seed'],category,'bootstrap'),alpha)
    loo=leave_one_out(a,alpha)
    sub=subsets(a,config['subset_replicates'],config['subset_fractions'],stream(config['seed'],category,'subsets'),alpha)
    nest=nested(a,config['nested_replicates'],config['inner_construction_fractions'],config['outer_assessment_fraction'],stream(config['seed'],category,'nested'),alpha)
    ordered=np.sort(a);rank=int(math.ceil((n-1)*(1-alpha))+1)
    iqr=float(np.quantile(a,.75)-np.quantile(a,.25));scale=iqr if iqr>0 else max(1.,abs(float(np.median(a)))*.1)
    stress={}
    for k in [1,2]:stress[f'drop_top_{k}']=empirical(ordered[:-k],alpha) if n>k else None
    for multiplier in config['extreme_replacement_iqr_multipliers']:
        for label,index in [('maximum',int(a.argmax())),('minimum',int(a.argmin()))]:
            changed=a.copy();changed[index]=a.max()+multiplier*scale
            stress[f'synthetic_replace_{label}_max_plus_{multiplier}_scale']=empirical(changed,alpha)
    subrows=[]
    for j,k in enumerate(sub['construction_sizes']):
        denom=int(sub['assessment_sizes'][j]);subrows.append({'fraction':config['subset_fractions'][j],'construction_n':int(k),'assessment_n':denom,'threshold':summarize(sub['thresholds'][:,j]),'mean_internal_fpr':float(sub['false_alarms'][:,j].mean()/denom) if denom else None})
    nestedrows=[{'fraction':config['inner_construction_fractions'][j],'construction_n':int(k),'assessment_n':nest['assessment_n'],'threshold':summarize(nest['thresholds'][:,j]),'mean_internal_fpr':float(nest['false_alarms'][:,j].mean()/nest['assessment_n'])} for j,k in enumerate(nest['construction_sizes'])]
    lag=float(np.corrcoef(a[:-1],a[1:])[0,1]) if n>2 and a[:-1].std()>0 and a[1:].std()>0 else None
    result={'n':n,'original_threshold':t,'empirical_rank_1based':rank,'calibration_exceedances':int((a>t).sum()),'score_summary':summarize(a),'quantile_methods':{m:float(np.quantile(a,1-alpha,method=m)) for m in ['lower','linear','higher','nearest','midpoint']},'unique_score_count':len(np.unique(a)),'exact_float32_values':bool(np.array_equal(a,a.astype(np.float32).astype(np.float64))),'filename_order_lag1':lag,'lag_limitation':'filename ordering is not acquisition chronology; no temporal-dependence or independence inference','top_scores_descending':ordered[-5:][::-1].tolist(),'bootstrap':summarize(boot),'bootstrap_original_threshold_mass':float(np.mean(boot==t)),'bootstrap_observed_max_mass':float(np.mean(boot==a.max())),'leave_one_out':summarize(loo) if loo is not None else None,'leave_one_out_changed_count':int(np.count_nonzero(loo!=t)) if loo is not None else None,'extreme_sensitivity':stress,'stress_scale':scale,'stress_scale_kind':'IQR' if iqr>0 else 'constant-score fallback max(1,.1*abs(median))','subsets':subrows,'nested':nestedrows,'empirical_order_statistic_tail':order_tail(n,rank,config['confidence']),'conformal':conformal(a,alpha),'tail_confidence_rule':tolerance(a,alpha,config['confidence'])}
    raw={'calibration_scores':a,'bootstrap_thresholds':boot,'leave_one_out_thresholds':loo,'subset_permutations':sub['permutations'],'subset_thresholds':sub['thresholds'],'subset_false_alarms':sub['false_alarms'],'subset_construction_sizes':sub['construction_sizes'],'subset_assessment_sizes':sub['assessment_sizes'],'nested_permutations':nest['permutations'],'nested_thresholds':nest['thresholds'],'nested_false_alarms':nest['false_alarms'],'nested_construction_sizes':nest['construction_sizes'],'nested_assessment_n':np.array(nest['assessment_n'])}
    return result,raw
