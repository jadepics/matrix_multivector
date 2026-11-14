# Esperimento AVX-512: riuso di X e accumulatori in registri

Questo esperimento aggiunge **`register_tiled`** mantenendo invariati i vecchi
kernel, in modo da ottenere confronti riproducibili. Non promette 400 GFLOPS:
il dato e' da misurare sullo Xeon Silver 4210 e con lo stesso protocollo.

## Perche' una variante dedicata

L'implementazione `multirow4_simd_blocked` (256x32) ricarica e salva le somme
parziali ogni 256 elementi di N. Il nuovo microkernel conserva i risultati
parziali nei registri SIMD per tutta la dimensione locale N e aggiorna Y una
sola volta. X[j,*] viene caricato una sola volta per un gruppo di righe,
riusando i valori del multivettore in piu' operazioni FMA.

L'implementazione utilizza intrinsics AVX-512F+FMA **soltanto** se il compilatore
abilita entrambe le estensioni (per il server, `-DMV_NATIVE=ON`). Sono
presenti quattro forme:

| k | Gruppo di righe | Accumulatori ZMM (fino a) |
|---|---:|---:|
| 1..8 | 12 | 12 |
| 9..16 | 8 | 16 |
| 17..24 | 8 | 24 |
| 25..32 | 6 | 24 |

I carichi/salvataggi della coda usano maschere AVX-512, senza leggere oltre i
buffer. Le ultime righe incomplete seguono il percorso scalare+SIMD sicuro.
Per k>32 e per macchine prive di AVX-512F/FMA e' previsto un fallback C.
Non sono usati flag come `-ffast-math`.

## Compilazione sul server (dalla root del progetto)

```bash
cmake -S . -B cmake-build-release-server-mpi \
  -DCMAKE_BUILD_TYPE=Release -DMV_NATIVE=ON -DMV_BLOCK_TUNING=OFF
cmake --build cmake-build-release-server-mpi -j 10
ctest --test-dir cmake-build-release-server-mpi \
  --output-on-failure
```

Prima di eseguire la campagna completa, verificare che nell'output del
programma il campo `implementation` sia `avx512_...` e non
`portable_no_avx512`. Questo dipende dalle opzioni di compilazione.

## Verifica breve del nuovo kernel

```bash
mpiexec --use-hwthread-cpus -n 4 \
  ./cmake-build-release-server-mpi/mvm \
  --M 257 --N 515 --k 32 --P 2 --Q 2 --threads 2 \
  --kernel register_tiled --generator random --seed 42 \
  --warmup 2 --reps 5 --check --breakdown
```

## Confronto completo, coerente con la precedente run a 40 thread

Eseguire dalla radice del progetto. La nuova campagna usa gli stessi 45
problemi e lo stesso layout MPI 2x2 / 10 thread per rank, ma almeno due
lanci indipendenti per attenuare gli outlier.

```bash
python3 scripts/run_campaign.py \
  --binary cmake-build-release-server-mpi/mvm \
  --base-sizes 512,1024,2048 --ratios 1:1,3:1,1:2 \
  --ks 3,6,8,20,32 --configs 2x2:10 \
  --kernels baseline,specialized,multirow4_simd_blocked,transposed_dot_simd_multiacc,register_tiled \
  --max-total-threads 40 --binding external \
  --launcher-args '--use-hwthread-cpus --map-by ppr:2:package:PE=10 --bind-to hwthread -x OMP_PLACES=threads' \
  --report-bindings --generator random --seed 42 \
  --reps 20 --warmup 3 --trials 2 --omp-places threads \
  --omp-proc-bind close --breakdown \
  --output results/openmp-register-tiled-40t-01
```

`--omp-places threads` e `--omp-proc-bind close` sono ora gestiti
esplicitamente dallo script per riprodurre la configurazione precedente.
Il file `metadata.json` registra le variabili d'ambiente risultanti.

Dopo la campagna:

```bash
python3 scripts/summarize_campaign.py \
  results/openmp-register-tiled-40t-01/summary.csv \
  --output results/openmp-register-tiled-40t-01/aggregated.csv
```

## Come interpretare i risultati

- Il campo `gflops` e' calcolato con il tempo **totale MPI+OpenMP**, non con
  il solo tempo del kernel CPU. Per un confronto equo con altri gruppi,
  verificare stessa definizione di GFLOPS, stesso carico, dimensioni,
  griglia MPI e numero di core/thread.
- Le colonne `compute_max_mean_s` e `bcast_max_mean_s`/`reduce_max_mean_s`
  permettono la diagnosi dei colli di bottiglia ma non vanno sommate
  ingenuamente: le massime per fase possono appartenere a rank differenti.
- Inizia confrontando `register_tiled` con `specialized` e con
  `multirow4_simd_blocked` sui k=20 e k=32 e sui casi M,N grandi.
- Il vantaggio locale su un'altra CPU non prova un vantaggio sullo Xeon:
  i dati decisivi sono quelli acquisiti sul server in condizioni controllate.
- Per `register_tiled` monitorare il binding dei thread e la localita' NUMA;
  AVX-512 puo' anche influenzare la frequenza operativa.
