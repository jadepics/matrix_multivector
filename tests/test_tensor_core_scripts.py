#!/usr/bin/env python3
"""Verifica autotuner/campagna con mvm simulato (nessuna GPU necessaria)."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
MOCK=ROOT/'tests'/'mock_tensor_core_mvm.py'


class TensorCoreScriptsTests(unittest.TestCase):
    def test_mock_campaign_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)
            args=[sys.executable,str(ROOT/'scripts'/'run_tensor_core_campaign.py'),
                  '--binary',str(MOCK),'--output',str(path/'output'),
                  '--preset','quick','--trials','1','--reps','2','--warmup','1','--timeout','20']
            result=subprocess.run(args,capture_output=True,text=True,timeout=30)
            self.assertEqual(result.returncode,0,result.stderr)
            summary=json.loads((path/'output'/'summary.json').read_text())
            self.assertEqual(summary['cases'],9)
            self.assertEqual(summary['runs'],9)
            self.assertEqual(summary['samples'],18)
            with (path/'output'/'aggregated.csv').open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),9)
            self.assertEqual({r['validation'] for r in rows},{'serial_pass'})
            self.assertTrue(all(float(r['relative_error'])>0 for r in rows))
            resume=subprocess.run(args+['--resume'],capture_output=True,text=True,timeout=30)
            self.assertEqual(resume.returncode,0,resume.stderr)
            wrong=subprocess.run(args+['--reps','4','--resume'],capture_output=True,text=True,timeout=10)
            self.assertNotEqual(wrong.returncode,0)

    def test_mock_tuning(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)
            command=[sys.executable,str(ROOT/'scripts'/'tune_cuda_tensor_core.py'),
                     '--binary',str(MOCK),'--output',str(path),
                     '--M','129','--N','257','--k-values','3,6',
                     '--trials','1','--reps','2','--warmup','1','--timeout','20']
            run=subprocess.run(command,capture_output=True,text=True,timeout=30)
            self.assertEqual(run.returncode,0,run.stderr)
            report=json.loads((path/'tensor_core_tuning_summary.json').read_text())
            self.assertEqual(report['winner'],'WMMA32x8x16')
            self.assertEqual(len(report['runs']),6)
            self.assertEqual(report['preflight'],'PASS')

    def test_mock_tuning_multiple_shapes_and_large_k(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)
            cmd=[sys.executable,str(ROOT/'scripts'/'tune_cuda_tensor_core.py'),
                 '--binary',str(MOCK),'--output',str(path),
                 '--shapes','33x17,17x34,51x17','--k-values','3,64,128,256',
                 '--trials','1','--reps','2','--warmup','1','--timeout','20']
            run=subprocess.run(cmd,capture_output=True,text=True,timeout=60)
            self.assertEqual(run.returncode,0,run.stderr)
            report=json.loads((path/'tensor_core_tuning_summary.json').read_text())
            self.assertEqual(report['shapes'],[[33,17],[17,34],[51,17]])
            self.assertEqual(report['k_values'],[3,64,128,256])
            self.assertEqual(report['winner'],'WMMA32x8x16')
            self.assertEqual(len(report['runs']),3*4*3)
            with (path/'tensor_core_tuning_summary.csv').open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),36)
            self.assertEqual({int(r['k']) for r in rows},{3,64,128,256})

    def test_mock_campaign_extra_shapes_and_k(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)
            cmd=[sys.executable,str(ROOT/'scripts'/'run_tensor_core_campaign.py'),
                 '--binary',str(MOCK),'--output',str(path/'out'),
                 '--preset','quick','--extra-shapes','51x17,17x34',
                 '--extra-k-values','64,128,256',
                 '--trials','1','--reps','2','--warmup','1','--timeout','20']
            result=subprocess.run(cmd,capture_output=True,text=True,timeout=60)
            self.assertEqual(result.returncode,0,result.stderr)
            summary=json.loads((path/'out'/'summary.json').read_text())
            self.assertEqual(summary['cases'],5*6)
            self.assertEqual(summary['runs'],5*6)
            self.assertEqual(summary['samples'],5*6*2)
            config=json.loads((path/'out'/'campaign.json').read_text())
            self.assertEqual(config['ks'],[3,8,37,64,128,256])
            self.assertIn([51,17],config['shapes'])
            self.assertIn([17,34],config['shapes'])
            res=subprocess.run(cmd+['--resume'],capture_output=True,text=True,timeout=60)
            self.assertEqual(res.returncode,0,res.stderr)



if __name__=='__main__': unittest.main()
