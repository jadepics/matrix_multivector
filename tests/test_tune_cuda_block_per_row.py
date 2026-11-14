"""Verifica la selezione globale dei warp e il parsing del CSV, senza CUDA."""

import csv
import importlib.util
import math
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "tune_cuda_block_per_row.py"
spec = importlib.util.spec_from_file_location("tuner", SCRIPT)
tuner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tuner)


class WarpTuningTests(unittest.TestCase):
    def test_punteggio_normalizzato_non_favorisce_k_grande(self):
        measurements = {
            (4, 3): 2e-6, (8, 3): 3e-6, (16, 3): 4e-6,
            (4, 32): 4e-3, (8, 32): 2e-3, (16, 32): 3e-3,
            (4, 13): 4e-4, (8, 13): 2e-4, (16, 13): 3e-4,
        }
        winner, scores = tuner.choose_global_winner(measurements)
        self.assertEqual(winner, 8)
        self.assertLess(scores[8], scores[4])

    def test_parita_preferisce_otto_warp(self):
        measurements = {(w, k): float(k) for w in (4, 8, 16) for k in (3, 37)}
        winner, _ = tuner.choose_global_winner(measurements)
        self.assertEqual(winner, 8)

    def test_csv_campioni(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "samples.csv"
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["kernel", "cuda_kernel_max_s"])
                writer.writeheader()
                writer.writerow({"kernel": "cuda_block_per_row", "cuda_kernel_max_s": "0.002"})
                writer.writerow({"kernel": "cuda_block_per_row", "cuda_kernel_max_s": "0.003"})
            self.assertEqual(tuner.read_kernel_samples(path, 2), [0.002, 0.003])
            with self.assertRaises(ValueError):
                tuner.read_kernel_samples(path, 3)

    def test_valori_generici(self):
        self.assertEqual(tuner.parse_numbers("3,13,32,37", "k"), (3, 13, 32, 37))
        with self.assertRaises(ValueError):
            tuner.parse_numbers("3,3", "k")


if __name__ == "__main__":
    unittest.main()
