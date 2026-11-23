"""Test senza MPI né perf dei piani e delle aggregazioni hardware."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_selected_kernel_campaigns as select
import summarize_selected_kernel_perf as summary


class SelectedPerfTests(unittest.TestCase):
    def test_six_kernels_distinct(self):
        self.assertEqual(len(select.SELECTED_KERNELS),6)
        self.assertEqual(len(set(select.SELECTED_KERNELS)),6)

    def test_plan_estimate(self):
        self.assertEqual(8*3*4,96)
        self.assertEqual(96*6*11,6336)

    def test_commands_are_per_kernel_same_plan(self):
        base=Path(__file__).resolve().parents[1]
        args=SimpleNamespace(output_root=Path('/tmp/unused-project-results'),
                             base_sizes='1024',include_q2=False,timeout=600,
                             binary=Path('/tmp/unbuilt-mvm'),action='pilot',pilot_cases=2)
        a=select.build_command(base,args,'register_tiled')
        b=select.build_command(base,args,'multirow4_simd_blocked')
        self.assertIn('register_tiled',a)
        self.assertIn('multirow4_simd_blocked',b)
        self.assertIn('smt-1x1:40,smt-2x1:20,smt-4x1:10,physical-5x1:4',a)
        self.assertEqual(a.count('--limit-cases'),1)
        self.assertEqual(a[a.index('--perf-groups')+1],'core,l1,l2,llc')
        self.assertEqual(a[a.index('--perf-reps')+1],'100,200')

    def test_invalid_negative_delta_rejected(self):
        base={'rank':'0','nonnegative_delta':'1', 'count_per_invocation':'10'}
        rows=[dict(base, event=e) for e in (*summary.CORE, *(ev for pair in summary.LEVELS.values() for ev in pair))]
        counts,rates,errors=summary.perf_per_case(rows,1)
        self.assertEqual(rates['l1'],1)
        rows[-1]['nonnegative_delta']='0'
        _,rates,errors=summary.perf_per_case(rows,1)
        self.assertIsNone(rates['llc'])
        self.assertIn('negative_or_invalid_delta', errors)

    def test_missing_rank_not_silently_zero(self):
        rows=[{'rank':'0','event':'L1-dcache-loads:u','nonnegative_delta':'1',
               'count_per_invocation':'100'}]
        _,rates,errors=summary.perf_per_case(rows,2)
        self.assertIsNone(rates['l1'])
        self.assertTrue(any('missing_or_invalid' in x for x in errors))

    def test_miss_rate_over_one_invalid(self):
        rows=[dict(rank='0', event=e,nonnegative_delta='1',count_per_invocation=str(2 if 'misses' in e else 1))
              for e in (*summary.CORE, *(ev for pair in summary.LEVELS.values() for ev in pair))]
        _,rates,errors=summary.perf_per_case(rows,1)
        self.assertIsNone(rates['l1'])
        self.assertIn('implausible_rate_l1',errors)


if __name__ == '__main__':
    unittest.main()
