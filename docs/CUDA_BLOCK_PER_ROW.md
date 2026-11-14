# CUDA Block per row: implementazione generale e tuning Turing

## Scopo

Il kernel `cuda_block_per_row` calcola il prodotto locale `Y = A * X` del progetto
MPI. `A` (m x n), `X` (n x k) e `Y` (m x k) sono **row-major**, in **double FP64**.
Non esistono implementazioni dedicate ai valori di `k` della traccia: ogni `k>0`
e ogni dimensione locale positiva utilizzano lo stesso kernel.

Sulla Quadro RTX 5000 (Turing, sm_75) un warp contiene 32 thread. La prima
configurazione usa **8 warp = 256 thread per blocco**: e' quella gia' usata
con successo nella baseline, non una configurazione dimostrata ottimale
per questo nuovo kernel.

## Ripartizione della computazione

- Una CTA (blocco CUDA) e' dedicata a una riga di A.
- Ogni warp divide logicamente le sue lane tra posizioni di `n` e colonne
  contigue di X. La larghezza in colonne e' calcolata a runtime come la
  potenza di 2 minima che copre `k`, con limite 32. Per `k > 32`, il medesimo
  codice scorre gruppi aggiuntivi di 32 colonne, senza altri kernel.
- Ogni lane conserva un accumulatore FP64 e percorre una sottosequenza di `n`
  usando `fma`.
- Si sommano i contributi intra-warp con `__shfl_down_sync` e quelli
  inter-warp con una piccola shared memory.
- Nessun `atomicAdd`, nessun buffer temporaneo Y, nessuna sincronizzazione
  fra blocchi; le code lungo `n`, `m` e `k` sono gestite.
- Come nella baseline, `A` viene caricata sulla GPU **una volta** fuori
  dal benchmark; ogni ripetizione misura separatamente H2D di X, kernel, D2H di Y.

La shared memory occupa `warp_per_blocco * 32 * sizeof(double)` byte:
1 KiB a 4 warp, 2 KiB a 8, 4 KiB a 16. La struttura del kernel resta
**block per row**, non shared tiled: la shared memory contiene solo somme
parziali, non tile degli operandi.

## Abilitazione con CLion (server)

Mantieni il toolchain remoto con CUDA 12.8 e queste opzioni CMake:

```
-DMV_NATIVE=ON -DMV_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_CUDA_COMPILER=/opt/cuda/12.8/bin/nvcc -DCUDAToolkit_ROOT=/opt/cuda/12.8
```

In CLion, seleziona il target `mvm`. **Primo smoke test** in Program arguments:

```
--M 256 --N 256 --k 13 --P 1 --Q 1 --threads 1 --kernel cuda_block_per_row --cuda-device 0 --cuda-threads 256 --warmup 3 --reps 20 --check --breakdown
```

Questo test include `k=13`, non appartenente ai cinque valori indicati
nella traccia, e dimostra che non dipendiamo da uno specifico `k`.

**Test medio/grande** sul server:

```
--M 4096 --N 4096 --k 3 --P 1 --Q 1 --threads 1 --kernel cuda_block_per_row --cuda-device 0 --cuda-threads 256 --warmup 3 --reps 20 --check --check-max-flops 200000000 --breakdown
```

Per `k=32` su 4096x4096, con validazione seriale abilitata, usa
`--check-max-flops 2000000000` (come nella baseline).

## Test prima del tuning

Dalla directory che contiene `CMakeLists.txt` sul server:

```
cmake --build cmake-build-release-server-mpi --parallel
ctest --test-dir cmake-build-release-server-mpi -R 'cuda_(baseline|block_per_row)' --output-on-failure
```

Per verificare anche il percorso MPI su piu' rank, avvia il test
`mpi_cuda_block_per_row_uneven` con CTest, se l'ambiente Open MPI supporta
il lancio multiprocesso. Quattro rank condividono la singola GPU: e' un test
**funzionale**, non un benchmark prestazionale comparabile a un solo rank.

## Tuning automatico: scegliere UNA configurazione generale

Il numero di warp per blocco non e' indipendente dal numero di thread:
**thread per blocco = 32 * warp per blocco**.
Non avrebbe senso mantenere 256 thread e utilizzare soltanto parte dei warp.

I candidati predefiniti sono 4, 8 e 16 warp (128, 256 e 512 thread), tutte
configurazioni ammesse da Turing. Il punto di partenza e' 8 warp, ma la
scelta e' fatta dalla GPU reale. La variante 2 warp / 64 thread puo' essere
aggiunta esplicitamente se il problema e' molto piccolo.

**Esecuzione** dal terminale del server, nella cartella del progetto:

```
python3 scripts/tune_cuda_block_per_row.py \
    --binary ./cmake-build-release-server-mpi/mvm \
    --output results/cuda_block_per_row_tuning
```

Il tuning:

1. verifica la correttezza su piccoli casi con k=1,7,37,65 per ogni candidato;
2. esegue il medesimo kernel per `k=3,13,32`, con `M=N=4096`, `warmup=3`,
   `reps=20` e due lanci indipendenti per combinazione;
3. raccoglie i campioni `cuda_kernel_max_s` degli **eventi CUDA** gia'
   prodotti dal programma;
4. calcola la mediana delle ripetizioni e dei lanci;
5. per ogni k normalizza rispetto al candidato piu' veloce;
6. sceglie il minimo della media geometrica dei rapporti, per dare lo
   **stesso peso a ciascun k** indipendentemente dalla sua durata;
7. stampa il vincitore (`--cuda-threads N`) e salva JSON, CSV e campioni.

I valori `k=3,13,32` coprono dimensioni del multivettore diverse, incluso
un k non obbligatorio: **il tuning NON compila ne' seleziona kernel specializzati**.
Per testare piu' casi (anche k > 32), senza cambiare implementazione:

```
python3 scripts/tune_cuda_block_per_row.py \
    --binary ./cmake-build-release-server-mpi/mvm \
    --k-values 3,6,8,13,20,32,37 \
    --output results/cuda_block_per_row_tuning_full
```

**Output:** `warp_tuning_summary.json`, `warp_tuning_summary.csv` e un
`*_samples.csv` per singola esecuzione. La scelta non modifica i sorgenti;
si passa in `--cuda-threads` nella configurazione Run di CLion.

La metrica di tuning e' il tempo **kernel-only**. Il tempo MPI end-to-end
(Bcast + copie GPU + kernel + Reduce) va misurato e confrontato a parte,
con gli stessi input e protocolli della baseline.

## Verifiche locali disponibili senza NVIDIA

```
python3 -m unittest discover -s tests -p 'test_*cuda_block*.py' -v
```

I test Python simulano la distribuzione matematica delle lane e verificano
la scelta statistica. **Non sostituiscono compilazione nvcc, test CTest
GPU, verifica con CUDA Compute Sanitizer o benchmark sul server.**

## Riferimenti NVIDIA

- Turing tuning guide: https://docs.nvidia.com/cuda/turing-tuning-guide/
- Warp shuffle `_sync`: https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html
- CUDA Nsight Compute: https://docs.nvidia.com/nsight-compute/ProfilingGuide/
