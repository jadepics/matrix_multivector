"""Unit test standard-library per la scelta dei tile e il report del tuning."""

from __future__ import annotations

import csv
import importlib.util
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / 'scripts' / 'tune_cache_hierarchy.py'
spec = importlib.util.spec_from_file_location('tune_cache_hierarchy', SCRIPT)
module = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(module)


class CacheHierarchyTests(unittest.TestCase):
    def setUp(self):
        self.args = Namespace(l1_kib=32, l2_kib=1024, l3_kib=14080,
                              threads_per_socket=20, l1_rows=16, outer_rows=64,
                              max_tile_n=4096)

    def test_reference_sizes(self):
        self.assertEqual(module.budget_for('l1', self.args), 32768)
        self.assertEqual(module.budget_for('l2', self.args), 1048576)
        self.assertEqual(module.budget_for('l3', self.args), 704 * 1024)
        self.assertEqual(module.register_bytes(16, 64, 32), 28672)
        self.assertEqual(module.blocked_bytes(256, 32), 74752)

    def test_budget_never_exceeded_for_all_k_and_tiers(self):
        for k in (3, 6, 8, 20, 32):
            for tier in ('l1', 'l2', 'l3'):
                for fraction in (0.5, 0.75, 0.9):
                    with self.subTest(k=k, tier=tier, fraction=fraction):
                        p = module.plan_profile(tier, k, fraction, self.args)
                        self.assertLessEqual(p['register_bytes'], p['target_bytes'])
                        self.assertLessEqual(p['blocked_bytes'], p['target_bytes'])
                        self.assertEqual(p['cache_m'] % 4, 0)
                        self.assertGreater(p['cache_n'], 0)
                        self.assertGreater(p['block_n'], 0)
                        self.assertEqual(p['design_k'], k)

    def test_cache_tile_takes_k_into_account(self):
        small = module.plan_profile('l1', 3, .75, self.args)
        large = module.plan_profile('l1', 32, .75, self.args)
        self.assertGreater(small['cache_n'], large['cache_n'])
        self.assertGreater(small['block_n'], large['block_n'])

    def test_lower_concurrency_enlarges_l3_budget(self):
        before = module.plan_profile('l3', 32, .75, self.args)
        self.args.threads_per_socket = 5
        after = module.plan_profile('l3', 32, .75, self.args)
        self.assertGreater(after['cache_n'], before['cache_n'])

    def test_aggregation_against_original(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / 'original').mkdir()
            (folder / 'l1_p75_k32').mkdir()
            p = module.plan_profile('l1', 32, .75, self.args)
            fields = ['M', 'N', 'k', 'P', 'Q', 'threads', 'kernel',
                      'mean_s', 'gflops', 'compute_max_mean_s']
            for name, factor in (('original', 1.0), ('l1_p75_k32', 0.8)):
                with (folder / name / 'summary.csv').open('w', newline='') as stream:
                    writer = csv.DictWriter(stream, fields)
                    writer.writeheader()
                    for trial in range(2):
                        for kernel in module.KERNELS:
                            time = (0.01 + trial * 0.001) * (factor if kernel != 'register_tiled' else 1.0)
                            writer.writerow(dict(M=1024, N=2048, k=32, P=2, Q=2, threads=10,
                                                 kernel=kernel, mean_s=time, gflops=100/time,
                                                 compute_max_mean_s=time * 0.9))
            module.analyze(folder, [p], [32], 2)
            with (folder / 'classifica.csv').open(newline='') as stream:
                ranking = list(csv.DictReader(stream))
            self.assertEqual(len(ranking), 2)
            self.assertAlmostEqual(float(ranking[0]['geomean_speedup']), 1.25)
            self.assertTrue((folder / 'confronti.csv').is_file())


if __name__ == '__main__':
    unittest.main()
