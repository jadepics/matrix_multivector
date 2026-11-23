#!/usr/bin/env python3
"""Test del piano esperimenti FP32, senza CUDA/MPI reali.

Il simulatore verifica schema CSV, input omogenei, selezione geometrie,
configurazioni, resumability e nessuna modifica ai preset legacy.
"""
import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location('cuda_mpi', ROOT/'scripts'/'run_cuda_mpi_global.py')
CAMPAIGN=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CAMPAIGN)

class PrecisionCampaignTests(unittest.TestCase):
    def test_precision_profiles_and_bytes(self):
        args=SimpleNamespace(fp32_baseline_threads=128,fp32_row_threads=256,fp32_tile=(16,64,8))
        configs=CAMPAIGN.profiles('precision',args)
        self.assertEqual(len(configs),7)
        self.assertEqual([CAMPAIGN.profile_precision(p) for p in configs],
                         ['FP64']*3+['FP32']*3+['FP16/FP32'])
        self.assertEqual([CAMPAIGN.input_bytes(p) for p in configs],[8]*3+[4]*3+[2])
        self.assertEqual([CAMPAIGN.output_bytes(p) for p in configs],[8]*3+[4]*4)
        self.assertTrue(all('--cuda-inputs' in p['flags'] for p in configs))
        self.assertEqual(configs[3]['flags'][1],'128')
        self.assertEqual(configs[5]['flags'][1],'16')
        self.assertEqual(CAMPAIGN.profiles('main'),CAMPAIGN.profiles('smoke'))

    def test_tuning_profiles(self):
        ps=CAMPAIGN.profiles('fp32-tuning')
        self.assertEqual(len(ps),11)
        self.assertTrue(all(CAMPAIGN.profile_precision(p)=='FP32' for p in ps))
        self.assertEqual(len({(p['kernel'],p['id']) for p in ps}),11)

    def test_precision_tables(self):
        args=SimpleNamespace(study='precision',trials=1,reps=2)
        sh=[(16,32)]; ks=[8]; gr=[(1,1),(2,2)]
        profiles=CAMPAIGN.profiles('precision',SimpleNamespace(
            fp32_baseline_threads=256,fp32_row_threads=512,fp32_tile=(16,32,4)))
        with tempfile.TemporaryDirectory() as td:
            out=Path(td); (out/'runs').mkdir()
            records={}; checks={}
            for prof in profiles:
                for p,q in gr:
                    key=CAMPAIGN.record_key(prof,16,32,8,p,q)
                    rid=key+'_t1'
                    path=Path('runs')/(rid+'_samples.csv')
                    with (out/path).open('w',newline='') as f:
                        fields=['M','N','k','P','Q','kernel','label','ranks','repetition',
                                'total_max_s','bcast_max_s','compute_max_s','reduce_max_s',
                                'cuda_h2d_max_s','cuda_kernel_max_s','cuda_d2h_max_s']
                        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
                        for rep in (1,2):
                            w.writerow({'M':16,'N':32,'k':8,'P':p,'Q':q,'kernel':prof['kernel'],
                                        'label':rid,'ranks':p*q,'repetition':rep,
                                        'total_max_s':0.001*(p*q),'bcast_max_s':0.00001,
                                        'compute_max_s':0.0008,'reduce_max_s':0.00001,
                                        'cuda_h2d_max_s':0.00001,'cuda_kernel_max_s':0.0007,
                                        'cuda_d2h_max_s':0.00001})
                    records[rid]={'study':'precision','label':rid,'kernel':prof['kernel'],
                                  'profile':prof['id'],'M':16,'N':32,'k':8,'P':p,'Q':q,
                                  'ranks':p*q,'trial':1,'cuda_threads':256,'checksum':0.,
                                  'preprocess_max_s':0.01,'check_status':'serial_pass',
                                  'samples_file':str(path),
                                  'total_max_s':0.001*p*q,'bcast_max_s':0.00001,
                                  'compute_max_s':0.0008,'reduce_max_s':0.00001,
                                  'cuda_h2d_max_s':0.00001,'cuda_kernel_max_s':0.0007,
                                  'cuda_d2h_max_s':0.00001,
                                  'cuda_pad_x_max_s':0.0001 if prof['kernel']=='cuda_tensor_core' else None}
                    checks['case_'+key]='serial_pass'
            CAMPAIGN.output_tables(args,out,sh,ks,gr,profiles,records,checks)
            a=CAMPAIGN.read_csv(out/'aggregated.csv')
            self.assertEqual(len(a),14)
            self.assertEqual({r['precision'] for r in a},{'FP64','FP32','FP16/FP32'})
            comp=CAMPAIGN.read_csv(out/'precision_comparison.csv')
            self.assertEqual(len(comp),14)
            self.assertEqual({r['input_dataset'] for r in comp},{'fp16-exact'})
            self.assertEqual(len(CAMPAIGN.read_csv(out/'grid_summary.csv')),14)

if __name__=='__main__':unittest.main()
