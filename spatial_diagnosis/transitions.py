"""Count false-positive additions and removals on the same saved pixels."""

from collections import Counter

import numpy as np

from inspection.registry import read
from multicategory.state import atomic_json, digest
from spatial_diagnosis.metrics import spatial_geometry
from spatial_diagnosis.protocol import CATEGORIES, ROOT


def compare(before, after, gt):
    groups = {name:Counter(added=0,removed=0) for name in
              ('normal','within_8px','over_8_to_32px','over_32px')}
    for a,b,g in zip(before,after,gt,strict=True):
        add = ~g & ~a & b
        remove = ~g & a & ~b
        if g.any():
            _, bins = spatial_geometry(g)
            regions = (bins<=1,(bins>=2)&(bins<=3),bins>=4)
            for name,region in zip(('within_8px','over_8_to_32px','over_32px'),regions):
                groups[name].update(added=int((add&region).sum()),removed=int((remove&region).sum()))
        else:
            groups['normal'].update(added=int(add.sum()),removed=int(remove.sum()))
    net = sum(v['added']-v['removed'] for v in groups.values())
    expected = int((after&~gt).sum())-int((before&~gt).sum())
    if net!=expected:
        raise ValueError('FP transition conservation failed')
    return {name:dict(counts) for name,counts in groups.items()}


def main():
    path = ROOT/'spatial-transitions.json'
    if path.exists():
        raise FileExistsError(path)
    results = {}
    references = {}
    for c in CATEGORIES:
        source = ROOT/'capture'/c
        data = read(source/'result.json')
        frozen = data['frozen_thresholds']['pixel']
        cal_sigma1 = data['calibrated_thresholds']['sigma1']
        references[c] = digest(source/'receipt.json')
        with np.load(source/'maps.npz',allow_pickle=False) as maps:
            gt = maps['gt'].astype(bool)
            baseline = maps['baseline']>frozen
            sigma1 = maps['sigma1']
            results[c] = {
                'add_sigma4_at_frozen_cutoff':compare(maps['sigma0']>frozen,baseline,gt),
                'bilinear_at_frozen_cutoff':compare(baseline,maps['bilinear']>frozen,gt),
                'recalibrate_sigma1_without_map_change':compare(sigma1>frozen,sigma1>cal_sigma1,gt),
            }
    atomic_json(path,{'categories':results,'capture_receipt_sha256':references,
                      'scope':'Matched strict-threshold false-positive transitions on the saved maps',
                      'source_sha256':digest(__file__)})


if __name__=='__main__':
    main()
