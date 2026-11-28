"""Exercise the public runtime, diagnostics, and command-line entry point on CUDA."""

import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from edge_runtime import DEFAULT_BACKEND
from edge_runtime.runtime import decode, open_runtime
from edge_runtime.study import GATE, rss
from edge_runtime.study_protocol import ROOT, finish, lock, source, stage, worker_budget
from multicategory.state import digest
from quality_supervisor.protocol import read


def identical(first, second):
    return (first.identity == second.identity and first.anomaly_score == second.anomaly_score
            and first.image_decision == second.image_decision
            and np.array_equal(first.score_map, second.score_map)
            and np.array_equal(first.binary_mask, second.binary_mask))


def main():
    with lock(), worker_budget() as (bound, worker_id):
        label = 'smoke'
        final, staging = stage(label, gate=GATE)
        if staging is None:
            report = read(final / 'result.json')
            if report['default_backend'] != DEFAULT_BACKEND:
                raise ValueError('Smoke was sealed for another default backend')
            return
        summary = read(ROOT / 'summary.json')
        if DEFAULT_BACKEND != summary['recommendation']['backend']:
            raise ValueError('Public default differs from verified recommendation')
        plan = read(ROOT / 'protocol.json')
        name = plan['cases']['bottle']['benchmark'][0]
        path = source(name, plan)
        frame = decode(path)
        flat = np.full_like(frame, 127)
        bound()
        with open_runtime('bottle') as runtime:
            first = runtime.inspect(frame)
            degraded = runtime.inspect(flat)
            try:
                runtime.inspect(frame.astype(np.float32))
            except ValueError as error:
                bad_input = str(error)
            else:
                raise AssertionError('Invalid dtype reached the model')
            try:
                runtime.inspect_file(staging / 'missing.png')
            except FileNotFoundError:
                pass
            else:
                raise AssertionError('Missing file was accepted')
        try:
            runtime.inspect(frame)
        except RuntimeError as error:
            closed_error = str(error)
        else:
            raise AssertionError('Closed runtime accepted a new request')

        bound()
        with open_runtime('bottle', diagnostics=True) as diagnostic:
            checked = diagnostic.inspect(frame)
            checked_degraded = diagnostic.inspect(flat)
        if not identical(first, checked) or not identical(degraded, checked_degraded):
            raise ArithmeticError('Optional quality measurement altered a PatchCore output')
        if first.quality is not None or checked_degraded.quality['status'] != 'WOULD_REJECT':
            raise ArithmeticError('Default or advisory rejection behavior differs from the contract')

        bound()
        arrays = staging / 'cli-arrays.npz'
        command = [sys.executable, '-B', '-m', 'edge_runtime', 'bottle', str(path), '--arrays', str(arrays)]
        started = time.perf_counter()
        run = subprocess.run(command, capture_output=True, text=True, check=True, timeout=90)
        process_wall_ms = 1000 * (time.perf_counter() - started)
        result = json.loads(run.stdout)
        with np.load(arrays, allow_pickle=False) as saved:
            if (result['backend'] != DEFAULT_BACKEND or result['anomaly_score'] != first.anomaly_score
                    or not np.array_equal(saved['score_map'], first.score_map)
                    or not np.array_equal(saved['binary_mask'], first.binary_mask)):
                raise ArithmeticError('Headless command result differs from Python runtime')
        finish(label, final, staging, {
            'source': name, 'source_sha256': digest(path), 'worker_id': worker_id,
            'default_backend': DEFAULT_BACKEND, 'cli_result': result,
            'cli_start_to_exit_wall_ms': process_wall_ms, 'parent_host_memory_bytes': rss(),
            'command': command[:-1] + ['<output>.npz'],
            'verification': {
                'default_diagnostics_disabled': True, 'quality_advisory_only': True,
                'flat_frame_diagnostic': checked_degraded.quality,
                'flat_frame_patchcore_decision': degraded.image_decision,
                'normal_frame_diagnostic': checked.quality,
                'invalid_input_error': bad_input,
                'missing_file_error': 'FileNotFoundError',
                'closed_runtime_error': closed_error,
            },
        }, gate=GATE)
        print('SMOKE SEALED', DEFAULT_BACKEND, flush=True)


if __name__ == '__main__':
    main()
