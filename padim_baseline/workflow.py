"""Bounded offline PaDiM stages; durable timings, stop and reap on failure."""
import argparse
import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from baseline.configuration import write_json


def workflow(store, evidence, wait_seconds=0):
    store,evidence=Path(store),Path(evidence)
    timings=[]
    stages=[(stage,'padim_baseline.run',900 if stage=='fit' else 600,['--stage',stage,'--store',str(store),'--config','padim_baseline/config.json']) for stage in ['fit','evaluate','benchmark','visualize']]
    for stage,module,limit,arguments in stages:
        command=['unshare','--user','--map-root-user','--net',sys.executable,'-B','-m',module]+arguments
        print('START',stage,flush=True);tick=time.monotonic();started=datetime.datetime.now(datetime.UTC).isoformat()
        with (evidence/f'{stage}.log').open('w') as log:
            process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            timeout=False
            try:
                exit_code=process.wait(timeout=limit)
            except BaseException:
                timeout=True
                try:os.killpg(process.pid,signal.SIGINT)
                except ProcessLookupError:pass
                try:process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    try:os.killpg(process.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
                    process.wait()
                exit_code=process.returncode
                raise
            finally:
                timings.append({'stage':stage,'command':command,'started_at_utc':started,'seconds':time.monotonic()-tick,'exit_code':process.returncode,'timeout_or_interruption':timeout,'supervisor_child_reaped':process.poll() is not None})
                write_json(evidence/'stage-timings.json',timings)
        print('END',stage,'exit',exit_code,'seconds',round(time.monotonic()-tick,3),flush=True)
        if exit_code:
            raise RuntimeError(f'{stage} failed; no later stage launched')
    print('ALL EXPERIMENT STAGES EXITED',flush=True)


def terminate(signum, frame):
    raise KeyboardInterrupt('Supervisor termination requested')


if __name__=='__main__':
    signal.signal(signal.SIGTERM,terminate)
    parser=argparse.ArgumentParser();parser.add_argument('--store',required=True);parser.add_argument('--evidence',required=True);parser.add_argument('--wait-seconds',type=int,default=1800);a=parser.parse_args()
    workflow(a.store,a.evidence,a.wait_seconds)
