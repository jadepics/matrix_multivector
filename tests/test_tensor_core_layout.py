#!/usr/bin/env python3
"""Riferimento indipendente CPU per indici/padding WMMA; NON emula GPU o FP32."""
import unittest

SHAPES=((32,8),(16,16),(8,32))
CASES=((1,1,1),(3,4,3),(7,13,6),(31,15,8),(32,16,13),
       (33,17,20),(65,37,32),(35,71,37),(3,129,65),(65,257,9))


def simulate(m,n,k,tm,tk):
    ap=((m+31)//32)*32
    np=((n+15)//16)*16
    kp=((k+31)//32)*32
    A=[((i*7+j*13)%21-10)/16 for i in range(m) for j in range(n)]
    X=[((j*5+c*11)%17-8)/16 for j in range(n) for c in range(k)]
    A_pad=[0.0]*(ap*np)
    X_pad=[0.0]*(np*kp)
    for i in range(m):
        for j in range(n):A_pad[i*np+j]=A[i*n+j]
    for j in range(n):
        for c in range(k):X_pad[c*np+j]=X[j*k+c]
    Y=[None]*(m*k)
    for r0 in range(0,ap,tm):
        for c0 in range(0,k,tk):
            for i in range(r0,min(r0+tm,m)):
                for c in range(c0,min(c0+tk,k)):
                    total=0
                    for j0 in range(0,np,16):
                        for j in range(j0,j0+16):
                            total+=A_pad[i*np+j]*X_pad[c*np+j]
                    if Y[i*k+c] is not None:
                        raise AssertionError('Overlapping tile writes')
                    Y[i*k+c]=total
    reference=[sum(A[i*n+j]*X[j*k+c] for j in range(n))
               for i in range(m) for c in range(k)]
    return Y,reference


class WmmaLayoutTests(unittest.TestCase):
    def test_all_shapes_and_irregular_sizes(self):
        for tm,tk in SHAPES:
            for m,n,k in CASES:
                with self.subTest(shape=(tm,tk),case=(m,n,k)):
                    result,reference=simulate(m,n,k,tm,tk)
                    self.assertEqual(result,reference)

if __name__=='__main__':unittest.main()
