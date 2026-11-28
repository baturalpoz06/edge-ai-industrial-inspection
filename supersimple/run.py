"""One leased CUDA worker, frozen protocol and conservative stage recovery."""
import argparse,datetime,fcntl,time,traceback,os
from supersimple.state import ROOT,initialize,check_inputs,check_sources,resource,progress,read,status,complete
from supersimple.train import train,validate_training
from supersimple.evaluate import calibration,evaluate,validate_calibration,validate_evaluation
from supersimple.benchmark import benchmark,validate_benchmark
from supersimple.comparison import comparisons
from dashboard.lease import BackendLease
from multicategory.state import atomic_json,Inconsistent


def run(prepare=False,verify=False,retry=False):
    ROOT.mkdir(exist_ok=True)
    with (ROOT/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);m=initialize();check_inputs(m);progress(m)
        atomic_json(ROOT/'runtime-environment'/(str(time.time_ns())+'.json'),{'at_utc':datetime.datetime.now(datetime.UTC).isoformat(),'pid':os.getpid(),'network_namespace':os.readlink('/proc/self/ns/net'),'interfaces':open('/proc/net/dev').read(),'ipv4_routes':open('/proc/net/route').read(),'argv':__import__('sys').argv,'mode':'prepare' if prepare else 'verify' if verify else 'worker'})
        if prepare:print('Task013 frozen protocol and preserved inputs verified',flush=True);return
        if verify:
            for c in m['categories']:
                for s,validator in [('train',validate_training),('calibration',validate_calibration),('evaluation',validate_evaluation),('benchmark',validate_benchmark)]:
                    if complete(c,s) is None:raise Inconsistent('Incomplete '+c+'/'+s)
                    validator(m,c)
                for s in m['protocol']['optional_robustness']['conditions']:
                    if complete(c,s):validate_evaluation(m,c,s)
            comparisons(m);print('VERIFIED all4 core experiments; no inference',flush=True);return
        current=None
        try:
            with BackendLease():
                resource(True)
                # No held-out prediction until all training finishes; all four
                # calibrations then freeze before the first clean evaluation.
                jobs=[('train',lambda c,i:train(m,c)),('calibration',lambda c,i:calibration(m,c)),('evaluation',lambda c,i:evaluate(m,c)),('benchmark',lambda c,i:benchmark(m,c,i))]
                for stage,action in jobs:
                    for i,c in enumerate(m['categories']):
                        current=(c,stage);p=ROOT/'status'/c/(stage+'.json')
                        if p.exists() and read(p)['status'] in ['FAILED','BLOCKED'] and not retry:raise Inconsistent('Diagnosed --retry-failed required: '+c+'/'+stage)
                        check_sources(m);action(c,i);progress(m)
                current=None;comparisons(m)
                # The optional phase is prespecified, but safely blocked resource
                # admission does not invalidate successfully sealed core work.
                for c in m['categories']:
                    for stage in m['protocol']['optional_robustness']['conditions']:
                        current=(c,stage)
                        try:resource(True,extra=512*1024**2)
                        except MemoryError as error:status(c,stage,'BLOCKED',str(error));progress(m);continue
                        evaluate(m,c,stage);progress(m)
                print('TASK013 CORE MATRIX COMPLETE 4 trained/calibrated/evaluated/paired-benchmarked models',flush=True)
        except BaseException as error:
            if current:status(*current,'BLOCKED' if isinstance(error,MemoryError) else 'FAILED',str(error))
            atomic_json(ROOT/'failures'/(str(time.time_ns())+'.json'),{'at_utc':datetime.datetime.now(datetime.UTC).isoformat(),'current':current,'type':type(error).__name__,'message':str(error),'traceback':traceback.format_exc()});progress(m);raise


if __name__=='__main__':
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group();g.add_argument('--prepare',action='store_true');g.add_argument('--verify-only',action='store_true');p.add_argument('--retry-failed',action='store_true');a=p.parse_args();run(a.prepare,a.verify_only,a.retry_failed)
