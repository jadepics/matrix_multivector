#include "cuda_block_per_row_internal.cuh"

#include <climits>

/* Una CTA (blocco) processa una riga, con riduzione della dimensione N.
   Le 32 lane di ogni warp sono ripartite logicamente in:
       [gruppo_j][colonna]
   Il numero di lane per colonna e' la minima potenza di due >= k,
   con limite naturale di 32. Questa e' una sola mappatura GENERALE:
   non esistono branch o kernel compilati per k=3,6,8,20,32.

   In particolare, per k piccolo piu' lane collaborano lungo N;
   per k grande le lane leggono colonne contigue di X (row-major).
   Ogni thread conserva soltanto un accumulatore del tipo T (float/double). */
template<typename T>
__global__ static void block_per_row_kernel(size_t m, size_t n, int k,
                                         int column_width_shift,
                                         const T *__restrict__ A,
                                         const T *__restrict__ X,
                                         T *__restrict__ Y)
{
    extern __shared__ __align__(16) unsigned char shared_raw[];
    T *partials=reinterpret_cast<T *>(shared_raw); // [warps_per_block][32]

    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
    const int warps = (int)blockDim.x >> 5;
    const int columns_per_warp = 1 << column_width_shift;
    const int j_per_warp = 32 >> column_width_shift;
    const int column_lane = lane & (columns_per_warp - 1);
    const int j_lane = lane >> column_width_shift;
    const size_t first_j = (size_t)warp * (size_t)j_per_warp + (size_t)j_lane;
    const size_t j_step = (size_t)warps * (size_t)j_per_warp;

    // Grid-stride sulle righe solo quando M supera la dimensione ammessa della grid.
    for (size_t row = (size_t)blockIdx.x; row < m; row += (size_t)gridDim.x) {
        const T *a_row = A + row * n;
        for (size_t c0 = 0; c0 < (size_t)k; c0 += (size_t)columns_per_warp) {
            const size_t col = c0 + (size_t)column_lane;
            T sum = T(0);

            // Le lane fuori dalla coda k partecipano comunque agli shuffle.
            if (col < (size_t)k) {
                for (size_t j = first_j; j < n; j += j_step)
                    sum = fma(a_row[j], X[j * (size_t)k + col], sum);
            }

            // Riduce i sottogruppi con la stessa colonna dentro il warp.
            // TUTTE le lane partecipano: mask=FULL_MASK valida anche alle code.
            for (int offset = j_per_warp >> 1; offset > 0; offset >>= 1)
                sum += __shfl_down_sync(0xffffffffu, sum,
                                        offset * columns_per_warp);

            // Solo il primo gruppo_j di ciascun warp scrive una somma.
            if (j_lane == 0)
                partials[warp * 32 + column_lane] = sum;
            __syncthreads();

            // Ogni colonna e' scritta una sola volta: nessun atomicAdd.
            if (warp == 0 && j_lane == 0 && col < (size_t)k) {
                T total = T(0);
                for (int w = 0; w < warps; ++w)
                    total += partials[w * 32 + column_lane];
                Y[row * (size_t)k + col] = total;
            }
            // Evita di sovrascrivere partials prima che warp 0 abbia finito.
            __syncthreads();
        }
    }
}

/* Launch non contiene specializzazioni per k. Il numero di lane-colonne
   e' calcolato automaticamente in modo uniforme per tutti i thread. */
template<typename T>
static cudaError_t block_per_row_launch_typed(size_t m, size_t n, int k,
                                     const T *dA, const T *dX, T *dY,
                                     int threads, cudaStream_t stream)
{
    int shift = 0;
    while (shift < 5 && (1 << shift) < k) ++shift;
    const int warps = threads / 32;
    const size_t blocks = m > (size_t)INT_MAX ? (size_t)INT_MAX : m;
    const size_t smem = (size_t)warps * 32 * sizeof(T);
    block_per_row_kernel<T><<<(unsigned)blocks, threads, smem, stream>>>(
        m, n, k, shift, dA, dX, dY);
    return cudaGetLastError();
}


cudaError_t cuda_block_per_row_launch(size_t m, size_t n, int k,
                                     const double *dA, const double *dX, double *dY,
                                     int threads, cudaStream_t stream)
{
    return block_per_row_launch_typed<double>(m,n,k,dA,dX,dY,threads,stream);
}

cudaError_t cuda_block_per_row_launch_fp32(size_t m, size_t n, int k,
                                          const float *dA, const float *dX, float *dY,
                                          int threads, cudaStream_t stream)
{
    return block_per_row_launch_typed<float>(m,n,k,dA,dX,dY,threads,stream);
}
