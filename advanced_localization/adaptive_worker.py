"""Execute the adaptive configuration sealed from development metrics."""
from advanced_localization.gpu import safe_run,worker
from advanced_localization.protocol import CATEGORIES, ROOT, freeze
from inspection.registry import read
from multicategory.state import digest

if __name__=='__main__':
    with worker('adaptive') as check:
        plan,manifest=freeze()
        adaptive=read(ROOT/'adaptive-config.json')
        assert digest(ROOT/'development-metrics.json')==adaptive['basis_sha256']
        for c in CATEGORIES:
            check()
            if not (ROOT/'blocked'/f'dev-{c}-joint.json').exists():
                safe_run('joint',c,adaptive['config'],plan['development_splits'][c],manifest)
