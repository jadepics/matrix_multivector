#!/usr/bin/env python3
"""Test senza GPU dello script di confronto CUDA (incluso un mvm simulato)."""

import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compare_cuda_kernels.py"
spec = importlib.util.spec_from_file_location("compare_cuda_kernels", SCRIPT)
campaign = importlib.util.module_from_spec(spec)
spec.loader.exec_module(campaign)




class CampaignTests(unittest.TestCase):
    def test_shape_parser(self):
        self.assertEqual(campaign.parse_shapes('256x256, 1024X4096'),
                         ((256,256),(1024,4096)))
        for value in ('256x0', '3,4', '256x256,256x256', '2x-1'):
            with self.assertRaises(ValueError):
                campaign.parse_shapes(value)

    def test_k_parser(self):
        self.assertEqual(campaign.parse_ks('3,6,8,20,32,37'), (3,6,8,20,32,37))
        for value in ('1,1','0,3','a,b'):
            with self.assertRaises(ValueError):
                campaign.parse_ks(value)

    def test_explicit_configs_and_flops(self):
        self.assertEqual(campaign.CONFIG['cuda_shared_tiled'],
                         ('--cuda-tile-m','16','--cuda-tile-n','32','--cuda-tile-k','4'))
        self.assertEqual(campaign.flops(4096,4096,32), 1073741824)
        cmd=campaign.kernel_command(Path('/tmp/mvm'),16,17,3,'cuda_block_per_row',0,1,
                                    20,3,'hello')
        self.assertIn('512',cmd)
        self.assertNotIn('--check',cmd)

    def test_summary_aggregation(self):
        trial_rows=[]
        for trial in (1,2,3):
            for kernel, t in (('cuda_baseline',3.),('cuda_block_per_row',2.),
                              ('cuda_shared_tiled',1.)):
                trial_rows.append({'M':10,'N':20,'k':3,'kernel':kernel,
                                   'trial':trial,'kernel_median_s':t,
                                   'total_median_s':t+1, 'h2d_median_s':.1,
                                   'd2h_median_s':.1,'compute_median_s':t,
                                   'bcast_median_s':0,'reduce_median_s':0,
                                   'preprocess_s':1,'memory_total_mib':1,
                                   'checksum':42,'cuda_threads':64})
        aggregated=campaign.summarize_trials(trial_rows,{(10,20,3)})
        self.assertEqual(len(aggregated),3)
        pairs=campaign.comparisons(aggregated,trial_rows)
        self.assertEqual(pairs[0]['fastest_kernel'],'cuda_shared_tiled')
        self.assertEqual(pairs[0]['shared_speedup_vs_baseline'],3)
        self.assertEqual(pairs[0]['shared_paired_speedup_vs_block'],2)
        self.assertEqual(pairs[0]['validation'],'serial_pass')

    def test_mock_end_to_end_and_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            mvm=root/'mvm'
            compiled = subprocess.run(['gcc', '-O2', '-std=c11', '-o', str(mvm),
                                       str(SCRIPT.parents[1] / 'tests' / 'mock_compare_cuda_mvm.c')],
                                      capture_output=True, text=True)
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            output=root/'campaign'
            args=[sys.executable,str(SCRIPT),'--binary',str(mvm),'--output',str(output),
                  '--preset','quick','--shapes','17x19,33x35','--k-values','3,6',
                  '--trials','2','--reps','3','--warmup','1', '--timeout','20']
            result=subprocess.run(args,capture_output=True,text=True,timeout=40)
            self.assertEqual(result.returncode,0,result.stderr)
            rows=campaign.read_csv(output/'comparison.csv')
            self.assertEqual(len(rows),4)
            self.assertEqual(len(campaign.read_csv(output/'trials.csv')),24)
            self.assertEqual(len(campaign.read_csv(output/'all_samples.csv')),72)
            self.assertTrue((output/'report.md').exists())
            self.assertTrue((output/'hardware.json').exists())
            graphs = list((output/'graphs').glob('*.svg'))
            self.assertEqual(len(graphs), 6)  # 2 forme × (tempi, GFLOPS, speedup)
            for svg in graphs:
                self.assertEqual(ET.parse(svg).getroot().tag,
                                 '{http://www.w3.org/2000/svg}svg')
            self.assertEqual(json.loads((output/'campaign.json').read_text())['status'],'complete')
            resumed=subprocess.run(args+['--resume'],capture_output=True,text=True,timeout=40)
            self.assertEqual(resumed.returncode,0,resumed.stderr)
            self.assertIn('PASS: campagna completa',resumed.stdout)
            wrong=subprocess.run(args+['--reps','4','--resume'],capture_output=True,text=True,timeout=10)
            self.assertNotEqual(wrong.returncode,0)
            self.assertIn('protocollo/binario',wrong.stderr)


if __name__ == '__main__':
    unittest.main()
