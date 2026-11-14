"""Test isolati dell'autotuning e della geometria, senza dipendere da CUDA."""
import csv
import importlib.util
import math
import json
from unittest.mock import patch
from types import SimpleNamespace
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "tune_cuda_shared_tiled.py"
spec = importlib.util.spec_from_file_location("tuner", SCRIPT)
tuner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tuner)


class TiledTuneTests(unittest.TestCase):
    def test_configurazioni_ammissibili(self):
        self.assertEqual(tuner.parse_tiles("16x8x64,32x8x64"),
                         ((16, 8, 64), (32, 8, 64)))
        for invalid in ("16x8x64,16x8x64", "16x7x64", "16x8", "16x8x128"):
            with self.assertRaises(ValueError):
                tuner.parse_tiles(invalid)

    def test_score_pesa_ogni_k_ugualmente(self):
        first, second = tuner.SUPPORTED[:2]
        measurements = {(first, 3): 2e-6, (second, 3): 4e-6,
                        (first, 37): 3e-3, (second, 37): 2e-3}
        winner, scores = tuner.select_global(measurements, (first, second))
        self.assertEqual(winner, first)
        self.assertLess(scores[first], scores[second])

    def test_parita_preferisce_default(self):
        tiles = (tuner.DEFAULT_TILE, tuner.SUPPORTED[0])
        values = {(t, k): float(k) for t in tiles for k in (3, 13, 37)}
        self.assertEqual(tuner.select_global(values, tiles)[0], tuner.DEFAULT_TILE)

    def test_comando_include_tile_e_non_specializza_k(self):
        command = tuner.arguments(Path("/tmp/mvm"), 7, 13, 37,
                                  (16, 8, 64), 0, 1, 1, 3)
        self.assertEqual(command[command.index("--cuda-tile-m")+1], "16")
        self.assertEqual(command[command.index("--cuda-tile-n")+1], "64")
        self.assertEqual(command[command.index("--cuda-tile-k")+1], "8")
        self.assertEqual(command[command.index("--k")+1], "37")
        self.assertNotIn("--cuda-threads", command)

    def test_lettura_campioni(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "samples.csv"
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["label","kernel","cuda_kernel_max_s"])
                writer.writeheader()
                writer.writerow({"label":"case", "kernel":"cuda_shared_tiled", "cuda_kernel_max_s":"0.002"})
                writer.writerow({"label":"case", "kernel":"cuda_shared_tiled", "cuda_kernel_max_s":"0.003"})
            self.assertEqual(tuner.read_kernel_samples(path, 2, "case"),[.002,.003])
            with self.assertRaises(ValueError):
                tuner.read_kernel_samples(path, 2, "other")
            with self.assertRaises(ValueError):
                tuner.read_kernel_samples(path, 3, "case")

    def test_mappatura_tiling_completa_e_senza_sovrapposizioni(self):
        for m, n, k in ((1, 1, 1), (7, 13, 3), (33, 65, 37), (32, 128, 20)):
            for bm, bk, bn in tuner.SUPPORTED:
                visited = set()
                for block_m in range(0, m, bm):
                    for block_k in range(0, k, bk):
                        for i in range(bm):
                            for c in range(bk):
                                if block_m+i < m and block_k+c < k:
                                    out = (block_m+i, block_k+c)
                                    self.assertNotIn(out, visited)
                                    visited.add(out)
                        self.assertEqual(sum(min(bn,n-d) for d in range(0,n,bn)), n)
                self.assertEqual(len(visited), m*k)


    def test_simulazione_numerica_tile_generico(self):
        # Modella gli indici dei tile, non pretende di emulare gli SM CUDA.
        for m, n, k in ((1, 1, 1), (7, 13, 3), (17, 65, 37)):
            A = [[((i*7+j*3)%13-6)/11 for j in range(n)] for i in range(m)]
            X = [[((j*5+c*7)%17-8)/19 for c in range(k)] for j in range(n)]
            reference = [[math.fsum(A[i][j]*X[j][c] for j in range(n))
                          for c in range(k)] for i in range(m)]
            for bm, bk, bn in tuner.SUPPORTED:
                result = [[0.0]*k for _ in range(m)]
                for rowbase in range(0,m,bm):
                    for colbase in range(0,k,bk):
                        accum = [[0.0]*bk for _ in range(bm)]
                        for nbase in range(0,n,bn):
                            tile_a = [[A[rowbase+i][nbase+d]
                                       if rowbase+i<m and nbase+d<n else 0.0
                                       for d in range(bn)] for i in range(bm)]
                            tile_x = [[X[nbase+d][colbase+c]
                                       if nbase+d<n and colbase+c<k else 0.0
                                       for c in range(bk)] for d in range(bn)]
                            for i in range(bm):
                                for c in range(bk):
                                    if rowbase+i<m and colbase+c<k:
                                        for d in range(min(bn,n-nbase)):
                                            accum[i][c] += tile_a[i][d]*tile_x[d][c]
                        for i in range(bm):
                            for c in range(bk):
                                if rowbase+i<m and colbase+c<k:
                                    result[rowbase+i][colbase+c] = accum[i][c]
                for i in range(m):
                    for c in range(k):
                        self.assertAlmostEqual(result[i][c], reference[i][c], places=12)

    def test_autotuning_completo_con_binario_simulato(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            binary = folder / 'mvm'
            binary.write_text('mock')
            output = folder / 'report'
            calls = []

            def simulate(command, timeout):
                calls.append(command)
                if '--check' in command:
                    return SimpleNamespace(returncode=0, stdout='',
                                           stderr='Validazione seriale: PASS')
                label = command[command.index('--label')+1]
                csv_file = Path(command[command.index('--samples')+1])
                bm = int(command[command.index('--cuda-tile-m')+1])
                reps = int(command[command.index('--reps')+1])
                with csv_file.open('w',newline='') as stream:
                    writer = csv.DictWriter(stream,fieldnames=['label','kernel','cuda_kernel_max_s'])
                    writer.writeheader()
                    for rep in range(reps):
                        writer.writerow({'label':label,'kernel':'cuda_shared_tiled',
                                         'cuda_kernel_max_s':str((bm/16)*0.001+rep*1e-8)})
                return SimpleNamespace(returncode=0,stdout='',stderr='')

            with patch.object(tuner,'run_command',side_effect=simulate):
                self.assertEqual(tuner.main([
                    '--binary',str(binary),'--output',str(output),
                    '--M','17','--N','23','--k-values','3,13',
                    '--tiles','16x8x64,32x8x64',
                    '--trials','2','--reps','3','--warmup','1']),0)
            report = json.loads((output/'tiled_tuning_summary.json').read_text())
            self.assertEqual(report['winner']['tile'],'BM16_BK8_BN64')
            self.assertEqual(len(report['runs']),8)
            self.assertEqual(len(calls), 8 + 2*5)
            self.assertTrue((output/'tiled_tuning_summary.csv').exists())


if __name__ == "__main__":
    unittest.main()
