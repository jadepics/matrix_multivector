"""Test locali del piano e dell'affinità; non richiedono MPI né perf."""
import importlib.util
import sys
import tempfile
import sqlite3
import json
import unittest
from pathlib import Path

PATH = Path(__file__).resolve().parents[1]/'scripts'/'run_hybrid_campaign.py'
spec = importlib.util.spec_from_file_location('hybrid', PATH)
hybrid = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hybrid)


class HybridCampaignTests(unittest.TestCase):
    def setUp(self):
        self.cpus = {
            0: {i: [i, i+20] for i in range(10)},
            1: {i+10: [i+10, i+30] for i in range(10)},
        }

    def test_24_configurations_and_distinct_cpu_sets(self):
        self.assertEqual(len(hybrid.PHYSICAL), 10)
        self.assertEqual(len(hybrid.SMT), 14)
        for mode, choices in (('physical', hybrid.PHYSICAL), ('smt', hybrid.SMT)):
            for spec in choices:
                config = hybrid.parse_config(mode, spec)
                plan = hybrid.placement_for(config, self.cpus)
                allcpus = [cpu for group in plan['ranks'] for cpu in group]
                self.assertEqual(len(allcpus), len(set(allcpus)))
                self.assertEqual(len(allcpus), config['logical_cpus'])
                self.assertEqual(len(plan['ranks']), config['ranks_count'])

    def test_optional_five_mpi_processes_four_physical_threads(self):
        self.assertNotIn('5x1:4', hybrid.PHYSICAL)
        self.assertIn('5x1:4', hybrid.EXTRA_PHYSICAL)
        config = hybrid.parse_config('physical', '5x1:4')
        self.assertEqual(config['name'], 'physical-5x1:4')
        self.assertEqual(config['ranks_count'], 5)
        place = hybrid.placement_for(config, self.cpus)
        self.assertEqual(len(place['ranks']), 5)
        self.assertEqual([len(v) for v in place['ranks']], [4]*5)
        self.assertEqual(len(set(place['cpu_flat'])), 20)

    def test_mpi_core_bindings(self):
        c = hybrid.parse_config('physical', '2x2:5')
        self.assertEqual(hybrid.placement_for(c, self.cpus)['ranks'],
                         [list(range(0,5)), list(range(5,10)),
                          list(range(10,15)), list(range(15,20))])
        c = hybrid.parse_config('smt','1x2:20')
        ranks=hybrid.placement_for(c,self.cpus)['ranks']
        self.assertTrue(all(x in set(range(0,10))|set(range(20,30)) for x in ranks[0]))
        self.assertTrue(all(x in set(range(10,20))|set(range(30,40)) for x in ranks[1]))

    def test_perf_parsing(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'stat.csv'
            path.write_text('126;;cycles:u;100.00;100.00;;\n21;;instructions:u;100.00;100.00;;\n4;;ref-cycles:u;100.00;100.00;;\n')
            data = hybrid.read_perf(path,hybrid.PERF_GROUPS['core'])
            self.assertEqual(data['cycles:u'][0],126.0)

    def test_perf_parsing_real_l1_output_without_user_suffix(self):
        # Estratto effettivo da perf 5.14 di calcpar, 16 novembre 2026.
        text = ('# started on Mon Nov 16 16:18:28 2026\n\n'
                '8965551157;;L1-dcache-loads;12640614899;100.00;;\n'
                '2966145335;;L1-dcache-load-misses;12640614899;100.00;33.08;of all L1-dcache accesses\n')
        got = hybrid.parse_perf_text(text, hybrid.PERF_GROUPS['l1'])
        self.assertEqual(got['L1-dcache-loads:u'][0], 8965551157)
        self.assertEqual(got['L1-dcache-load-misses:u'][0], 2966145335)

    def test_perf_parsing_all_groups_without_suffix(self):
        for group, events in hybrid.PERF_GROUPS.items():
            lines = '\n'.join(f'{100+i};;{e.removesuffix(":u")};1000;100.00;;'
                              for i,e in enumerate(events))
            got = hybrid.parse_perf_text(lines, events)
            self.assertEqual(list(got), list(events), group)

    def test_perf_multiplexing_and_missing_are_rejected(self):
        with self.assertRaisesRegex(RuntimeError, 'attivo solo'):
            hybrid.parse_perf_text('42;;cycles;1000;50.00;;\n', ('cycles:u',))
        with self.assertRaisesRegex(RuntimeError, 'non trovati'):
            hybrid.parse_perf_text('42;;cycles;1000;100.00;;\n', ('instructions:u',))
        with self.assertRaisesRegex(RuntimeError, 'duplicato'):
            hybrid.parse_perf_text('42;;cycles;1000;100.00;;\n43;;cycles:u;1000;100.00;;\n', ('cycles:u',))

    def test_export_incremental(self):
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder)
            (output/'manifest.json').write_text(json.dumps({
                'plan': {'perf_reps': [100,200], 'perf_groups':['core']}}))
            db=sqlite3.connect(output/'campaign.sqlite3')
            hybrid.init_db(db)
            case={'mode':'physical','name':'physical-1x1:1', 'config':'physical-1x1:1',
                  'M':512,'N':512,'k':32,'P':1,'Q':1,'threads':1,
                  'ranks_count':1,'kernel':'register_tiled','trial':0,
                  'event_group':'core','perf_repetitions':100}
            a='example__perf-core-N100'
            b='example__perf-core-N200'
            with db:
                for key in (a,b):
                    db.execute('INSERT INTO completed VALUES (?,?,?,?,?)',
                               (key,'perf',json.dumps(case),json.dumps({'mean_s':'0.3'}),'now'))
                db.execute('INSERT INTO counters VALUES (?,?,?,?,?)',
                           (a,0,'cycles:u',1000,'1000;;cycles:u'))
                db.execute('INSERT INTO counters VALUES (?,?,?,?,?)',
                           (b,0,'cycles:u',2400,'2400;;cycles:u'))
            hybrid.export(db,output)
            with (output/'perf_incremental.csv').open() as file:
                rows=list(__import__('csv').DictReader(file))
            self.assertEqual(len(rows),1)
            self.assertEqual(float(rows[0]['count_per_invocation']),14.0)
            db.close()

    def test_case_count(self):
        self.assertEqual(9*8*9*(len(hybrid.PHYSICAL)+len(hybrid.SMT)),15552)
        self.assertEqual(15552*(3+2*len(hybrid.PERF_GROUPS)),171072)

    def test_select_configs(self):
        all_configs = [hybrid.parse_config(mode, spec)
                       for mode, options in [('physical',hybrid.PHYSICAL),('smt',hybrid.SMT)]
                       for spec in options]
        result = hybrid.filter_configs(all_configs, 'physical-2x2:5,smt-2x2:10')
        self.assertEqual([x['name'] for x in result], ['physical-2x2:5','smt-2x2:10'])
        with self.assertRaises(ValueError):
            hybrid.filter_configs(all_configs,'physical-2x2:5,physical-2x2:5')
        with self.assertRaises(ValueError):
            hybrid.filter_configs(all_configs,'physical-1x4:10')


if __name__=='__main__':
    unittest.main()

# I test aggiuntivi sotto sono eseguibili anche direttamente via unittest.
