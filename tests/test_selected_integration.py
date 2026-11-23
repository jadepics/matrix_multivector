"""Test E2E offline: preflight del piano e aggregazione CSV senza hardware remoto."""
import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_hybrid_campaign as hybrid
import summarize_selected_kernel_perf as sumperf


class E2EOffline(unittest.TestCase):
    def test_runner_accepts_5x1_and_preserves_24_default(self):
        with tempfile.TemporaryDirectory() as td:
            binfile=Path(td)/'mvm'
            binfile.write_bytes(b'test')
            sockets={0:{i:[i,i+20] for i in range(10)},
                     1:{i+10:[i+10,i+30] for i in range(10)}}
            argv=['run_hybrid_campaign.py','--binary',str(binfile),'--output',str(Path(td)/'out'),
                  '--base-sizes','1024','--configs','smt-1x1:40,smt-2x1:20,smt-4x1:10,physical-5x1:4',
                  '--kernels','register_tiled','--dry-run']
            with patch.object(sys,'argv',argv),patch.object(hybrid,'cpu_topology',return_value=sockets):
                with contextlib.redirect_stdout(io.StringIO()) as captured:
                    hybrid.main()
            self.assertIn('96 casi',captured.getvalue())
            self.assertIn('1056 lanci MPI',captured.getvalue())

    def test_aggregation_reads_realistic_export(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            kernel='register_tiled'
            folder=root/kernel
            folder.mkdir()
            header=['phase','config','M','N','k','kernel','P','Q','threads','ranks_count','mean_s']
            with (folder/'summary_integrated.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=header);w.writeheader()
                for t in [0.0108,0.011,0.0112]:
                    w.writerow(dict(phase='timing',config='smt-1x1:40',M=1024,N=1024,k=32,
                                    kernel=kernel,P=1,Q=1,threads=40,ranks_count=1,mean_s=t))
            perf_header=['config','M','N','k','kernel','P','Q','threads','ranks_count',
                         'rank','event','nonnegative_delta','count_per_invocation']
            with (folder/'perf_incremental.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=perf_header);w.writeheader()
                counts={'cycles:u':1000,'instructions:u':500,'ref-cycles:u':1000,
                        'L1-dcache-loads:u':100,'L1-dcache-load-misses:u':10,
                        'l2_rqsts.all_demand_data_rd:u':50,'l2_rqsts.demand_data_rd_miss:u':5,
                        'LLC-loads:u':10,'LLC-load-misses:u':1}
                for e,c in counts.items():
                    w.writerow(dict(config='smt-1x1:40',M=1024,N=1024,k=32,kernel=kernel,
                                   P=1,Q=1,threads=40,ranks_count=1,rank=0,event=e,
                                   nonnegative_delta=1,count_per_invocation=c))
            records=sumperf.summarize(root,kernels=(kernel,))
            self.assertEqual(len(records),1)
            r=records[0]
            self.assertEqual(r['status'],'ok')
            self.assertAlmostEqual(r['median_time_s'],0.011)
            self.assertAlmostEqual(r['l1_miss_rate'],0.1)
            self.assertAlmostEqual(r['l2_miss_rate'],0.1)
            self.assertAlmostEqual(r['llc_miss_rate'],0.1)
            self.assertAlmostEqual(r['l1_mpki'],20)


if __name__=='__main__':
    unittest.main()
