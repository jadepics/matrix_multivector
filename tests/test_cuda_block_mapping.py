"""Simula in CPU la mappa lane/j/colonna del kernel, NON il runtime CUDA.

La simulazione rileva errori di copertura, code di k e riduzioni per warp.
La compilazione nvcc e le prestazioni devono comunque essere verificate sulla GPU.
"""

import math
import random
import unittest


def simulated_block_per_row(a, x, m, n, k, warps):
    shift = 0
    while shift < 5 and (1 << shift) < k:
        shift += 1
    width = 1 << shift
    j_per_warp = 32 // width
    result = [0.0] * (m * k)
    for row in range(m):
        for c0 in range(0, k, width):
            partials = [[0.0] * width for _ in range(warps)]
            for w in range(warps):
                for c_lane in range(width):
                    col = c0 + c_lane
                    if col >= k:
                        continue
                    for j_lane in range(j_per_warp):
                        first_j = w * j_per_warp + j_lane
                        acc = 0.0
                        for j in range(first_j, n, warps * j_per_warp):
                            acc += a[row*n+j] * x[j*k+col]
                        partials[w][c_lane] += acc
            for c_lane in range(width):
                col = c0+c_lane
                if col < k:
                    result[row*k+col] = sum(partials[w][c_lane] for w in range(warps))
    return result


class MappingTests(unittest.TestCase):
    def test_dimensioni_non_multiple_e_k_generici(self):
        random.seed(30)
        for m, n, k in ((1,1,1),(3,4,3),(7,9,6),(2,37,8),
                        (11,21,13),(2,67,20),(3,31,32),(2,73,37),(1,7,65)):
            a = [random.uniform(-1, 1) for _ in range(m*n)]
            x = [random.uniform(-1, 1) for _ in range(n*k)]
            reference = [sum(a[i*n+j]*x[j*k+c] for j in range(n))
                         for i in range(m) for c in range(k)]
            for warps in (2, 4, 8, 16):
                actual = simulated_block_per_row(a,x,m,n,k,warps)
                for left, right in zip(actual, reference):
                    self.assertTrue(math.isclose(left,right,rel_tol=1e-12,abs_tol=1e-12),
                                    (m,n,k,warps,left,right))


if __name__ == "__main__":
    unittest.main()
