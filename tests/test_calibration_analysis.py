"""Mathematical examples and leakage/integrity contracts for Task 008."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
from calibration_analysis.statistics import empirical,conformal,tolerance,binomial_interval,one_sided_bounds,minimum_zero_error_n,leave_one_out,bootstrap,nested,stream


class CalibrationMathTests(unittest.TestCase):
    def test_higher_and_strict_ties(self):
        self.assertEqual(empirical(np.arange(41)),38.)
        self.assertEqual(empirical([1,1,1]),1.)
        self.assertEqual(int((np.array([1,1,2])>empirical([1,1,1])).sum()),1)
        self.assertEqual(empirical([7]),7.)
        for s in [[],[1,np.nan],[np.inf]]:
            with self.assertRaises(ValueError):empirical(s)

    def test_conformal_rank_and_infinite_sentinel(self):
        r=conformal(np.arange(49));self.assertEqual(r['rank_1based'],48);self.assertEqual(r['threshold'],47.)
        self.assertFalse(conformal(np.arange(12))['finite'])
        self.assertIsNone(conformal(np.arange(12))['threshold'])
        self.assertEqual(conformal(np.arange(19))['rank_1based'],19)
        self.assertEqual(conformal(np.arange(99))['rank_1based'],95)

    def test_known_binomial_endpoints(self):
        r=binomial_interval(0,10);self.assertEqual(r[0],0.)
        self.assertAlmostEqual(r[1],1-.025**.1)
        r=binomial_interval(10,10);self.assertEqual(r[1],1.)
        self.assertAlmostEqual(r[0],.025**.1)
        self.assertAlmostEqual(binomial_interval(1,2)[0],1-np.sqrt(.975))
        self.assertAlmostEqual(binomial_interval(1,2)[1],np.sqrt(.975))
        self.assertAlmostEqual(one_sided_bounds(0,10,.05)[1],1-.05**.1)
        with self.assertRaises(ValueError):binomial_interval(1,0)

    def test_zero_error_sample_size_and_tolerance(self):
        self.assertEqual(minimum_zero_error_n(.05,.05),59)
        self.assertEqual(minimum_zero_error_n(.01,.05),299)
        self.assertFalse(tolerance(np.arange(49))['finite'])
        self.assertFalse(tolerance(np.arange(56))['finite'])
        self.assertTrue(tolerance(np.arange(59))['finite'])
        self.assertEqual(tolerance(np.arange(59))['rank_1based'],59)

    def test_leave_one_out_known(self):
        np.testing.assert_array_equal(leave_one_out(np.arange(5)),[4,4,4,4,3])
        self.assertIsNone(leave_one_out([1]))

    def test_bootstrap_reproducible_and_support(self):
        a=bootstrap(np.arange(20),200,stream(42,'leather','bootstrap'))
        b=bootstrap(np.arange(20),200,stream(42,'leather','bootstrap'))
        np.testing.assert_array_equal(a,b);self.assertTrue(np.isin(a,np.arange(20)).all())

    def test_nested_separates_construction_and_assessment(self):
        r=nested(np.arange(12),20,[.5,.75,1],.2,stream(42,'toothbrush','nested'))
        for permutation in r['permutations']:
            pool=permutation[:10];assessment=permutation[10:]
            self.assertFalse(set(pool)&set(assessment))
        self.assertEqual(r['assessment_n'],2)
        self.assertEqual(r['thresholds'].shape,(20,3))

    def test_tiny_target_does_not_hang(self):
        n=minimum_zero_error_n(1e-20,.05)
        self.assertGreater(n,10**20);self.assertLess(n,4*10**20)

    def test_conformal_tied_scores_strict_comparison(self):
        r=conformal(np.ones(19))
        self.assertTrue(r['finite']);self.assertEqual(r['threshold'],1.)
        self.assertFalse(bool(1.>r['threshold']))
        self.assertLessEqual(r['marginal_bound'],.05)

    def test_subsets_and_nested_counts_reconstruct(self):
        from calibration_analysis.statistics import subsets
        a=np.arange(20,dtype=float)
        sub=subsets(a,10,[.25,.5,1.],stream(42,'x','sub'))
        for i,permutation in enumerate(sub['permutations']):
            for j,k in enumerate(sub['construction_sizes']):
                fit=permutation[:k];held=permutation[k:]
                self.assertFalse(set(fit)&set(held))
                threshold=empirical(a[fit]);self.assertEqual(threshold,sub['thresholds'][i,j])
                self.assertEqual(int((a[held]>threshold).sum()),int(sub['false_alarms'][i,j]))
        r=nested(a,10,[.5,.75,1.],.2,stream(42,'x','nest'))
        for i,permutation in enumerate(r['permutations']):
            held=permutation[r['pool_n']:]
            for j,k in enumerate(r['construction_sizes']):
                fit=permutation[:k];self.assertFalse(set(fit)&set(held))
                threshold=empirical(a[fit]);self.assertEqual(threshold,r['thresholds'][i,j])
                self.assertEqual(int((a[held]>threshold).sum()),int(r['false_alarms'][i,j]))


class CalibrationIsolationTests(unittest.TestCase):
    def test_normal_adapter_never_reads_test_summary(self):
        import json
        from unittest.mock import patch
        from calibration_analysis.run import normal_input
        from multicategory.state import atomic_json,digest
        with tempfile.TemporaryDirectory() as d:
            source=Path(d);e=source/'experiments/leather/patchcore'
            (e/'fit').mkdir(parents=True);(e/'fit/model.pt').write_bytes(b'fixture checkpoint identity only')
            paths=['leather/train/good/0.png','leather/train/good/1.png']
            atomic_json(e/'fit/result.json',{'model_sha256':digest(e/'fit/model.pt')})
            atomic_json(e/'calibration/result.json',{'paths':paths,'thresholds':{'image_scores':[1.,2.],'image':2.}})
            entry={'category':'leather','calibration':paths,'train':['leather/train/good/2.png'],'test':['leather/test/good/0.png'],'config':{}}
            original=Path.read_text
            def guarded(path,*a,**kw):
                self.assertNotIn('evaluation',str(path));return original(path,*a,**kw)
            with patch.object(Path,'read_text',guarded):result=normal_input(source,entry)
            self.assertEqual(result['scores'],[1.,2.])
            entry['test']=[paths[0]]
            with self.assertRaises(Exception):normal_input(source,entry)

    def test_descriptive_barrier_and_successful_resume_hashes(self):
        from unittest.mock import patch
        from calibration_analysis.run import describe,category_analysis
        from multicategory.state import atomic_json,seal,digest,Inconsistent
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);atomic_json(root/'manifest.json',{})
            m={'categories':['leather']}
            with self.assertRaises(Inconsistent):describe(root,m)
            p=root/'categories/leather';atomic_json(p/'result.json',{'test':'already complete'})
            seal(p,{'manifest_sha256':digest(root/'manifest.json'),'analysis_stage':'categories/leather'})
            with patch('calibration_analysis.run.diagnostic') as compute:
                self.assertFalse(category_analysis(root,m,'leather'));compute.assert_not_called()
            (p/'result.json').write_text('corrupt')
            with self.assertRaises(Inconsistent):category_analysis(root,m,'leather')

    def test_prospective_gate_examples(self):
        import json
        from calibration_analysis.run import prospective
        p=prospective(json.loads(Path('calibration_analysis/protocol.json').read_text()))
        self.assertEqual(p['familywise_zero_error_minimum_per_endpoint'],125)
        self.assertEqual(p['co_primary_one_category_zero_error_n'],72)
        self.assertNotIn('threshold',p['illustrative_new_calibration_rule'])
        k=p['fixed_n_normal_gate']['max_false_positives'];delta=p['familywise_error_per_gate']
        self.assertLessEqual(one_sided_bounds(k,200,delta)[1],.05)
        self.assertGreater(one_sided_bounds(k+1,200,delta)[1],.05)

    def test_preserved_only_corruption_blocks_resume(self):
        from calibration_analysis.run import check_inputs,sources
        from multicategory.state import atomic_json,digest,Inconsistent
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/'old-scientific-artifact.json';p.write_text('unchanged')
            atomic_json(root/'manifest.json',{});atomic_json(root/'frozen/manifest.json',{})
            m={'source_sha256':sources(),'input_sha256':{},'preservation_sha256':{str(p):digest(p)}}
            check_inputs(root,m);p.write_text('changed')
            with self.assertRaises(Inconsistent):check_inputs(root,m)

    def test_prospective_power_cutoff_and_binomial_formula(self):
        from calibration_analysis.power import allowed_errors,family_power
        self.assertEqual(allowed_errors(200,.05,.05/30),1)
        r=family_power(200,.01)
        expected=.99**200+200*.01*.99**199
        self.assertAlmostEqual(r['individual_gate_pass_probability'],expected)
        self.assertAlmostEqual(r['family_pass_if_independent_equal_rate_gates'],expected**30)
        self.assertEqual(r['family_pass_lower_union_bound'],0.)

    def test_powered_size_from_hypothetical_margin(self):
        from calibration_analysis.power import calculate,SPEC
        r=calculate(SPEC);row=r['first_n_meeting_power_example']
        self.assertIsNotNone(row);self.assertGreater(row['n'],200)
        self.assertGreaterEqual(row['family_pass_lower_union_bound'],.9)

    def test_power_recovers_sealed_staging_without_recalculation(self):
        from unittest.mock import patch
        from calibration_analysis import power
        from multicategory.state import atomic_json,seal,digest
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);stage=root/'prospective-power.staging'
            atomic_json(stage/'specification.json',power.SPEC);atomic_json(stage/'result.json',{'specification':power.SPEC})
            seal(stage,{'source_sha256':digest(power.__file__)})
            with patch.object(power,'calculate') as calculate:
                power.main(root);calculate.assert_not_called()
            self.assertTrue((root/'prospective-power/receipt.json').exists())
            with patch.object(power,'calculate') as calculate:
                power.main(root);calculate.assert_not_called()

    def test_power_incomplete_evidence_is_preserved(self):
        from unittest.mock import patch
        from calibration_analysis import power
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);stage=root/'prospective-power.staging';stage.mkdir();(stage/'partial.txt').write_text('preserve')
            with patch.object(power,'calculate',return_value={'specification':power.SPEC}):power.main(root)
            old=list(root.glob('prospective-power.incomplete-*/partial.txt'))
            self.assertEqual(len(old),1);self.assertEqual(old[0].read_text(),'preserve')
