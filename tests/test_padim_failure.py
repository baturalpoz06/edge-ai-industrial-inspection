"""Exercise the frozen CLI's actual failure guard without GPU allocation stress."""
import argparse
import ast
import datetime
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import torch
from baseline.configuration import write_json
from padim_baseline.run import read_config


class ResourceFailureTests(unittest.TestCase):
    def test_cuda_oom_records_memory_stops_and_propagates(self):
        # Execute the actual source CLI guard unchanged, injecting only stage and
        # hardware interfaces. This leaves the experiment's frozen source intact.
        source=Path('padim_baseline/run.py')
        tree=ast.parse(source.read_text(),filename=str(source))
        guards=[n for n in tree.body if isinstance(n,ast.If) and '__name__' in ast.unparse(n.test)]
        self.assertEqual(len(guards),1)
        actual_guard=compile(ast.Module(body=guards,type_ignores=[]),str(source),'exec')
        oom=torch.cuda.OutOfMemoryError('Simulated CUDA exhaustion; no real allocation')
        fit=Mock(side_effect=oom);evaluate=Mock();benchmark=Mock()
        counters={'allocated_bytes':123,'reserved_bytes':456,'peak_allocated_bytes':789,'peak_reserved_bytes':1024}
        namespace={'__name__':'__main__','argparse':argparse,'Path':Path,'read_config':read_config,
                   'initialize':lambda c:{'scope':'simulated interfaces'},'fit':fit,'evaluate':evaluate,'benchmark':benchmark,
                   'write_json':write_json,'datetime':datetime,'memory':lambda:counters,
                   'torch':SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:True))}
        with tempfile.TemporaryDirectory() as d,patch.object(sys,'argv',['padim_baseline.run','--stage','fit','--store',d]):
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                exec(actual_guard,namespace)
            failure=json.loads((Path(d)/'fit-failure.json').read_text())
            self.assertEqual(failure['error_type'],'OutOfMemoryError')
            self.assertEqual(failure['cuda_memory'],counters)
            self.assertIn('no CPU/random-weight fallback',failure['policy'])
            self.assertIn('Simulated CUDA exhaustion',failure['error'])
            self.assertFalse((Path(d)/'run/fit.json').exists())
        fit.assert_called_once();evaluate.assert_not_called();benchmark.assert_not_called()
