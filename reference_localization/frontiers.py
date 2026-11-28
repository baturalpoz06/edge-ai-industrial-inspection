"""Exact tied-score frontiers and certified category-specific recall bounds."""
import numpy as np



def curve(hist, cutoff, scale):
    scores = hist['score'][::-1]
    p = np.r_[0, np.cumsum(hist['positive'][::-1], dtype=np.int64)]
    f = np.r_[0, np.cumsum(hist['negative'][::-1], dtype=np.int64)]
    if not (p[-1] and f[-1] and np.isfinite(scale) and scale > 0):
        raise ValueError('Undefined ranking or invalid normal scale')
    index = int(np.searchsorted(-scores, -np.float32(cutoff), side='left'))
    return {'events':(scores.astype(np.float64)-float(np.float32(cutoff)))/scale,
            'tp':p, 'fp':f, 'index':index, 'iou':p/(p[-1]+f)}


def point(curves, indices):
    result = {}
    for (category, c), i in zip(curves.items(), indices, strict=True):
        tp, fp, g = int(c['tp'][i]), int(c['fp'][i]), int(c['tp'][-1])
        result[category] = {'tp':tp, 'fp':fp, 'fn':g-tp, 'tn':int(c['fp'][-1])-fp,
                            'iou':tp/(g+fp), 'recall':tp/g, 'fp_per_gt':fp/g}
    return {'categories':result, **{k:sum(r[k] for r in result.values())/len(result)
                                  for k in ('iou','recall')}}


def shared(curves, floors, recalls=(.5,.6,.7,.8,.85,.88,.9,.91,.92,.93,.94,.95,.97,.99,1.)):
    # Sweep from +infinity toward -infinity. An event is represented just below
    # the tied score. Equal normalized events from different categories enter together.
    events = np.concatenate([c['events'] for c in curves.values()])
    order = np.argsort(-events, kind='stable')
    sorted_events = events[order]
    ends = np.r_[np.flatnonzero(sorted_events[1:] != sorted_events[:-1]), len(events)-1]
    del events
    rdiff = np.concatenate([np.diff(c['tp'])/c['tp'][-1] for c in curves.values()])
    recall = np.cumsum(rdiff[order])
    del rdiff
    idiff = np.concatenate([np.diff(c['iou']) for c in curves.values()])
    iou = np.cumsum(idiff[order])
    del idiff, order
    n = len(curves)
    recall = np.r_[0, recall[ends]/n]
    iou = np.r_[0, iou[ends]/n]
    event_keys = sorted_events[ends]
    del ends, sorted_events
    first_guard_key = min(c['events'][int(np.searchsorted(c['tp'], floors[k]*c['tp'][-1], side='left'))-1]
                          for k,c in curves.items())
    first_guard = int(np.searchsorted(-event_keys, -first_guard_key, side='left'))+1
    recorded = point(curves, [c['index'] for c in curves.values()])
    zero = [int(np.searchsorted(-c['events'], 0, side='left')) for c in curves.values()]
    if zero != [c['index'] for c in curves.values()]:
        raise ValueError('Explicit lambda=0 does not reconstruct recorded strict decisions')

    def optimum(target, start):
        # A small tolerance is followed by exact confusion reconstruction. It
        # protects the boundary from accumulation error, rather than relaxing it.
        start = max(start, int(np.searchsorted(recall, target-1e-10, side='left')))
        while start < len(iou):
            i = start + int(np.argmax(iou[start:]))
            k = event_keys[i-1] if i else np.inf
            indices = [int(np.searchsorted(-c['events'], -k, side='right')) for c in curves.values()]
            exact = point(curves, indices)
            if exact['recall']+1e-15 >= target:
                if abs(exact['iou']-iou[i]) > 1e-9:
                    raise ArithmeticError('Shared frontier reconstruction drift')
                return exact
            # Only arithmetic-adjacent states can be invalid. Move the slice
            # past all states whose exactly reconstructed recall is too low.
            start = i+1
        return None

    return {'recorded_lambda_zero':recorded, 'distinct_normalized_events':len(event_keys),
            'all_negative':point(curves,[0]*n),
            'all_positive':point(curves,[len(c['tp'])-1 for c in curves.values()]),
            'macro_recall_only':{str(r):optimum(r,0) for r in recalls},
            'macro_recall_and_safeguards':{str(r):optimum(r,first_guard) for r in recalls},
            'scope':'Exact tied event sweep in float64 normalized coordinates. Endpoints and strict recorded threshold included. Diagnostic thresholds omitted.'}


def category_bounds(curves, floors, bins=1000, target=.9):
    """Round recall down for feasible solutions, up for optimistic solutions."""
    minimum = int(np.ceil(target*bins*len(curves)))

    def solve(guarded, ceiling):
        dp = np.zeros(1)
        for category,c in curves.items():
            tp = c['tp']
            g = int(tp[-1])
            valid = tp/g >= floors[category] if guarded else slice(None)
            r = (tp[valid]*bins + (g-1 if ceiling else 0))//g
            choices = np.full(bins+1, -np.inf)
            np.maximum.at(choices, r, c['iou'][valid])
            combined = np.full(len(dp)+bins, -np.inf)
            for j in np.flatnonzero(np.isfinite(choices)):
                destination = combined[j:j+len(dp)]
                np.maximum(destination, dp+choices[j], out=destination)
            dp = combined
        return float(dp[minimum:].max()/len(curves))

    result = {}
    for label,guarded in (('macro_recall_only',False),('macro_recall_and_safeguards',True)):
        lower, upper = solve(guarded,False), solve(guarded,True)
        if lower > upper+1e-12 or not np.isfinite([lower,upper]).all():
            raise ArithmeticError('Invalid category-specific frontier bounds')
        result[label] = {'feasible_lower_iou':lower,'optimistic_upper_iou':upper}
    return {'target_recall':target,'recall_bin_width':1/bins,
            'method':'Dynamic programming. Downward rounding proves feasibility. Upward rounding supplies an upper bound.',
            **result}
