"""Resume from the recorded pre-sample benchmark import error."""
from inspection.registry import read
from multicategory.state import atomic_json,digest,inspect_stage
from advanced_localization.gpu import worker
from advanced_localization.protocol import CATEGORIES,ROOT,freeze,now
from advanced_localization.final_gpu import benchmark

if __name__=='__main__':
    with worker('benchmark-recovery') as check:
        _,m=freeze()
        f=read(ROOT/'finalists.json')['finalists']
        original=[p for p in (ROOT/'workers').glob('*-final/receipt.json') if not read(p)['success']]
        assert len(original)==1
        log=ROOT/'final-stderr.log'
        assert "NameError: name 'SOURCE' is not defined" in log.read_text()
        branches=set(n for spec in f for n in spec['branches'])
        test_dirs=[ROOT/'raw'/'test'/c/n for c in CATEGORIES for n in branches]
        for p in test_dirs:
            assert inspect_stage(p)['finalists_sha256']==digest(ROOT/'finalists.json')
        for c in CATEGORIES:
            check()
            benchmark(c,f,m,m['categories'][c]['train'])
            print('FINAL BENCHMARK',c,flush=True)
        atomic_json(ROOT/'benchmark-recovery.json',{
            'code_before_sha256':'58ab188cc2cbfb3de893218ac3af7cb709e80f63a163711ab5e86966aadbd36b',
            'code_after_sha256':digest('advanced_localization/final_gpu.py'),
            'reason':'Missing SOURCE import in benchmark before collecting samples. Benchmark-only recovery.',
            'failed_receipt':str(original[0]),'failed_receipt_sha256':digest(original[0]),
            'failed_log_sha256':digest(log),'test_receipts_reused':{str(p):digest(p/'receipt.json') for p in test_dirs},
        })
        atomic_json(ROOT/'final-run.json',{'complete':True,'utc':now(),'benchmark_recovered':True})
