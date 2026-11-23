#include "cuda_shared_tiled_internal.cuh"

#include <climits>

/* Un blocco calcola BM x BK elementi contigui del risultato Y.
   Le lane consecutive corrispondono alle colonne contigue di Y, in row-major.
   BM*BK thread caricano cooperativamente A[BM,BN] e X[BN,BK] in shared.
   L'accumulo usa T (float/double) in un registro per thread; scrittura Y unica.

   IMPORTANTE: anche i thread fuori dai limiti restano attivi alle barriere.
   Questo e' necessario su Turing (independent thread scheduling). */
template<typename T, int BM, int BN, int BK>
__global__ static void shared_tiled_kernel(size_t m, size_t n, int k,
                                        const T *__restrict__ A,
                                        const T *__restrict__ X,
                                        T *__restrict__ Y)
{
    extern __shared__ __align__(16) unsigned char tile_raw[];
    T *tile = reinterpret_cast<T *>(tile_raw);
    // Padding di un elemento T per riga: con BN=32/64 si evita che righe
    // diverse di A insistano sugli stessi banchi shared quando il warp
    // elabora piu' righe e legge lo stesso indice di profondita'.
    T *tile_a = tile;                  // [BM][BN+1]
    T *tile_x = tile + BM * (BN + 1); // [BN][BK]

    const int local_m = (int)threadIdx.y;
    const int local_k = (int)threadIdx.x;
    const int tid = local_m * BK + local_k;
    const int threads = BM * BK;
    T accumulator = T(0);

    // Nessuna specializzazione per k: le CTA su x coprono tutte le colonne.
    // Una CTA aggiuntiva viene usata solo quando la griglia x non basta.
    for (size_t row_base = (size_t)blockIdx.y * BM;
         row_base < m;
         row_base += (size_t)gridDim.y * BM) {
        // Anche la griglia x usa grid-stride, per k molto grandi.
        for (size_t col_base = (size_t)blockIdx.x * BK;
             col_base < (size_t)k;
             col_base += (size_t)gridDim.x * BK) {
            const size_t out_row = row_base + (size_t)local_m;
            const size_t out_col = col_base + (size_t)local_k;
            const bool out_valid = out_row < m && out_col < (size_t)k;
            accumulator = T(0);

            for (size_t n0 = 0; n0 < n; n0 += BN) {
                const int depth_count = (int)((n - n0 < BN) ? (n - n0) : BN);

                // Lettura di tile A in ordine contiguo (coalescente).
                for (int t = tid; t < BM * BN; t += threads) {
                    const int a_row = t / BN;
                    const int a_depth = t % BN;
                    if (a_depth < depth_count && row_base + (size_t)a_row < m)
                        tile_a[a_row * (BN + 1) + a_depth] = A[(row_base + (size_t)a_row) * n + n0 + (size_t)a_depth];
                }
                // Lettura cooperativa della porzione di X: colonne adiacenti
                // nella memoria globale, con gestione dei bordi lungo k.
                for (int t = tid; t < BN * BK; t += threads) {
                    const int x_depth = t / BK;
                    const int x_col = t % BK;
                    if (x_depth < depth_count && col_base + (size_t)x_col < (size_t)k)
                        tile_x[t] = X[(n0 + (size_t)x_depth) * (size_t)k + col_base + (size_t)x_col];
                }
                __syncthreads();

                if (out_valid) {
                    // BN noto in compilazione, ma le code N sono generali.
                    #pragma unroll 4
                    for (int d = 0; d < depth_count; ++d)
                        accumulator = fma(tile_a[local_m * (BN + 1) + d],
                                          tile_x[d * BK + local_k], accumulator);
                }
                // Nessun thread puo' sovrascrivere i tile prima che ogni
                // warp abbia finito la fase di calcolo corrente.
                __syncthreads();
            }
            if (out_valid)
                Y[out_row * (size_t)k + out_col] = accumulator;
        }
    }
}

/* Geometrie limitate a candidati sensati su Turing. Ogni variante compila
   lo STESSO algoritmo parametrico, senza diramazioni basate su k. */
bool cuda_shared_tiled_shape_supported(int tile_m, int tile_n, int tile_k)
{
    return (tile_m == 16 && tile_n == 32 && tile_k == 4) ||
           (tile_m == 16 && tile_n == 32 && tile_k == 8) ||
           (tile_m == 16 && tile_n == 64 && tile_k == 8) ||
           (tile_m == 32 && tile_n == 64 && tile_k == 8) ||
           (tile_m == 16 && tile_n == 32 && tile_k == 16);
}

template<typename T>
static cudaError_t shared_tiled_launch_typed(size_t m, size_t n, int k,
                                     const T *dA, const T *dX, T *dY,
                                     int tile_m, int tile_n, int tile_k,
                                     cudaStream_t stream)
{
    if (!cuda_shared_tiled_shape_supported(tile_m,tile_n,tile_k))
        return cudaErrorInvalidConfiguration;

    // CUDA supporta <= 65535 blocchi per dimensione y su sm_75.
    const size_t max_x = (size_t)INT_MAX;
    const size_t max_y = 65535u;
    const size_t need_x = 1 + ((size_t)k - 1) / (size_t)tile_k;
    const size_t need_y = 1 + (m - 1) / (size_t)tile_m;
    const dim3 blocks((unsigned)(need_x > max_x ? max_x : need_x),
                      (unsigned)(need_y > max_y ? max_y : need_y));
    const dim3 threads((unsigned)tile_k, (unsigned)tile_m);
    const size_t smem = ((size_t)tile_m * (size_t)(tile_n + 1) +
                         (size_t)tile_n * (size_t)tile_k) * sizeof(T);

    if (tile_m == 16 && tile_n == 32 && tile_k == 4)
        shared_tiled_kernel<T,16,32,4><<<blocks,threads,smem,stream>>>(m,n,k,dA,dX,dY);
    else if (tile_m == 16 && tile_n == 32 && tile_k == 8)
        shared_tiled_kernel<T,16,32,8><<<blocks,threads,smem,stream>>>(m,n,k,dA,dX,dY);
    else if (tile_m == 16 && tile_n == 64 && tile_k == 8)
        shared_tiled_kernel<T,16,64,8><<<blocks,threads,smem,stream>>>(m,n,k,dA,dX,dY);
    else if (tile_m == 32 && tile_n == 64 && tile_k == 8)
        shared_tiled_kernel<T,32,64,8><<<blocks,threads,smem,stream>>>(m,n,k,dA,dX,dY);
    else
        shared_tiled_kernel<T,16,32,16><<<blocks,threads,smem,stream>>>(m,n,k,dA,dX,dY);
    return cudaGetLastError();
}


cudaError_t cuda_shared_tiled_launch(size_t m, size_t n, int k,
                                     const double *dA, const double *dX, double *dY,
                                     int tile_m, int tile_n, int tile_k, cudaStream_t stream)
{
    return shared_tiled_launch_typed<double>(m,n,k,dA,dX,dY,tile_m,tile_n,tile_k,stream);
}

cudaError_t cuda_shared_tiled_launch_fp32(size_t m, size_t n, int k,
                                          const float *dA, const float *dX, float *dY,
                                          int tile_m, int tile_n, int tile_k, cudaStream_t stream)
{
    return shared_tiled_launch_typed<float>(m,n,k,dA,dX,dY,tile_m,tile_n,tile_k,stream);
}
