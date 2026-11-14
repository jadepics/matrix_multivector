# CUDA Shared tiled FP64 — Quadro RTX 5000 (Turing, sm_75)

## Obiettivo e invarianti

`cuda_shared_tiled` esegue il prodotto locale `Y = A * X` con `A` di dimensione
`m x n`, `X` di dimensione `n x k` e `Y` di dimensione `m x k`, tutte **row-major
FP64**. E' un **unico algoritmo** per qualsiasi `k > 0`: non ci sono percorsi
specifici per `k=3,6,8,20,32` (ne' per altri valori). Varia soltanto la
**geometria del tile** in fase di tuning.

- CUDA baseline e Block per row restano invariati; anche il codice MPI/OpenMP
  continua a funzionare.
- `A` viene copiata sul device una volta durante la preparazione, fuori dai
  tempi. Ogni invocazione copia `X` H2D, esegue il kernel, copia `Y` D2H.
- Gli stessi CUDA Events delle versioni precedenti misurano le tre fasi.
- Nessuna atomica, nessuna conversione FP16/FP32, nessuna Tensor Core.
- La validazione seriale avviene fuori dai tempi se si passa `--check`.

## Mappatura CUDA

Ciascun blocco calcola il tile del risultato `Y` di dimensione `BM x BK`.

- `blockDim=(BK, BM)`: **un thread per elemento di Y**.
- Lane consecutive elaborano colonne contigue (`BK`), mentre i gruppi successivi
  elaborano righe contigue. Un thread conserva un accumulatore FP64 in registro.
- Ad ogni passo di profondita' `BN`, i thread caricano cooperativamente
  `A[BM, BN]` e `X[BN, BK]` in memoria condivisa.
- Shared memory: `A[BM][BN+1]` (una colonna di padding per ridurre conflitti
  tra banchi con piu' righe nello stesso warp) e `X[BN][BK]`.
- Due `__syncthreads()` per passo: dopo caricamento e dopo consumo dei tile.
  Anche i thread fuori dai bordi partecipano alle barriere.
- Gli ultimi tile parziali di `m`, `n` e `k` sono gestiti senza accessi illegali.
- Le geometrie sono istanze dello **stesso kernel template C++ CUDA**,
  generate a compilazione con valori noti. Il dispatch dipende solo da `BM,BN,BK`,
  **mai da k**.

## Candidati iniziali, tutti in FP64

La notazione dello script e' `BMxBKxBN`, mentre le opzioni CLI sono distinte:
`--cuda-tile-m BM --cuda-tile-n BN --cuda-tile-k BK`.

| BM | BK | BN | Thread/blocco | Warp | Shared bytes con padding |
|---:|---:|---:|---:|---:|---:|
|16|4|32|64|2|5248|
|16|8|32|128|4|6272|
|16|8|64|128|4|12416|
|32|8|64|256|8|20736|
|16|16|32|256|8|8320|

**Default iniziale: BM=16, BK=8, BN=64** (128 thread, 4 warp).
Non si applicano automaticamente i 512 thread di Block per row: la riduzione
tra warp non esiste in Shared tiled, quindi le ottimizzazioni sono differenti.

L'implementazione volutamente accetta queste cinque geometrie, per rendere il
confronto riproducibile e limitare configurazioni poco sensate. Non abbiamo
misurato ancora quale sia migliore sulla GPU reale. Lo script seleziona una
**unica geometria globale** pesando allo stesso modo i diversi valori di `k`.

## Compilazione (server via CLion)

Conserva le opzioni CMake del progetto gia' usate per gli altri kernel:

```text
-DMV_NATIVE=ON -DMV_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_CUDA_COMPILER=/opt/cuda/12.8/bin/nvcc -DCUDAToolkit_ROOT=/opt/cuda/12.8
```

Ricarica CMake e ricompila il target `mvm`. Non serve introdurre nuove librerie.

### Primo test in CLion: Program arguments

```text
--M 256 --N 257 --k 13 --P 1 --Q 1 --threads 1 --kernel cuda_shared_tiled --cuda-device 0 --warmup 3 --reps 20 --check --breakdown
```

La versione di default produce un tile `16x8x64`.
Nell'output attendi `Validazione seriale: PASS` e:

```text
CUDA device=0, thread/blocco=128
CUDA Shared tiled: BM=16 BN=64 BK=8, shared memory/blocco=12416 byte
```

Il testo preciso dell'output puo' essere separato da altri warning hardware.

### Test C e MPI (facoltativi, richiedono GPU)

```bash
ctest --test-dir cmake-build-release-server-mpi -R 'cuda_(baseline|block_per_row|shared_tiled)' --output-on-failure
```

`cuda_shared_tiled` esegue 45 casi deterministici (9 forme x 5 geometrie),
ciascuno con due invocazioni sul contesto persistente e controllo della
sentinella dopo `Y`. Per MPI multi-rank (4 processi su una GPU):

```bash
ctest --test-dir cmake-build-release-server-mpi -R mpi_cuda_shared_tiled_uneven --output-on-failure
```

Il test multi-rank e' funzionale, NON e' un benchmark competitivo con un solo
processo; il server ha una sola GPU condivisa.

## Autotuning completo

Da CLion si puo' usare una configurazione remota che lanci `/usr/bin/python3` e
lo script seguente dal **working directory** della root del progetto; in
alternativa, il terminale SSH integrato in CLion:

```bash
python3 scripts/tune_cuda_shared_tiled.py \
  --binary ./cmake-build-release-server-mpi/mvm \
  --output /home/gpica/cuda_shared_tiled_tuning
```

Questo avvia i casi di correttezza (incluso `k=65`), poi 2 prove indipendenti
con 20 ripetizioni ciascuna per ogni geometria, su `M=N=4096` e
`k=3,6,8,13,20,32,37`. L'ordine dei candidati viene ruotato a ogni prova.
La metrica selezionata e' la **mediana dei CUDA Events del solo kernel**.
Lo score globale e' la media geometrica dei rallentamenti rispetto al migliore
per ciascun `k`: nessun `k` domina solo perche' dura di piu'.

Per un secondo tuning piu' rigoroso, dopo aver visto i primi risultati:

```bash
python3 scripts/tune_cuda_shared_tiled.py \
  --binary ./cmake-build-release-server-mpi/mvm \
  --output /home/gpica/cuda_shared_tiled_tuning_final \
  --trials 5 --reps 20 --warmup 3
```

Il tuning produce `tiled_tuning_summary.json`, `tiled_tuning_summary.csv` e i
campioni grezzi CSV. Al termine stampa i tre argomenti CLI del tile selezionato.
I campioni hanno un'etichetta che codifica BM/BK/BN; il formato CSV CUDA
preesistente non e' stato alterato, cosi' i report precedenti restano leggibili.

Il tuning seleziona una configurazione valida per l'insieme dei casi provati,
NON una promessa di ottimalita' universale per tutte le forme e gli hardware.

## Benchmark finale e confronto

Quando avremo il risultato del tuning, usare i parametri scelti nei benchmark
con lo stesso `--M`, `--N`, `--k`, `--P`, `--Q`, `--reps`, `--warmup` e seed delle
altre varianti. Per `4096x4096x32`, se si richiede `--check`, impostare anche
`--check-max-flops 2000000000`. Per `k=3` bastano `200000000`.

La metrica principale del tuning e' il solo tempo del kernel; durante la
campagna confrontare anche i tempi completi (H2D, kernel, D2H, MPI).

## Verifiche senza GPU

```bash
python3 -m unittest discover -s tests -p 'test_tune_cuda_shared_tiled.py' -v
```

Questi test NON sostituiscono la compilazione `nvcc` e la validazione CUDA
sul server: nel contesto di preparazione dello ZIP non abbiamo tale hardware.

## Fonti tecniche

- NVIDIA Turing Tuning Guide: https://docs.nvidia.com/cuda/turing-tuning-guide/
- NVIDIA CUDA Programming Guide (shared memory e sincronizzazioni):
  https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html
