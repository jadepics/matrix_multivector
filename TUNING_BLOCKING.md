# Esperimento di tuning: Multirow4 SIMD Blocked

Questo pacchetto contiene **solo i file nuovi/modificati** e va applicato alla versione
del progetto che gia' contiene il kernel `multirow4_simd_blocked` e lo script
`scripts/run_campaign.py` aggiornato.

## Modifiche

- `src/kernel.c`: sostituisce le costanti scritte a mano `128` e `16` con
  `MV_BLOCK_N` e `MV_BLOCK_K` per ripetere le 9 varianti sperimentali.
  Nell'applicazione normale il default finale e' 256x32.
- `CMakeLists.txt`: permette il tuning SOLO con `MV_BLOCK_TUNING=ON`.
  Le build normali usano 256x32 anche con cache obsolete del vecchio tuning.
- `tests/test_core.c`: controlla anche i confini 64 e 8 dei nuovi blocchi.
- `scripts/tune_blocking.py`: compila, valida, misura e aggrega le varianti.

Il kernel `multirow4_simd` originale rimane **invariato**. Anche
`multirow4_simd_blocked` conserva il proprio algoritmo: cambia soltanto la
coppia di dimensioni dei blocchi. Ogni combinazione produce un binario
**Release** autonomo e ottimizzabile dal compilatore. Lo script passa
`-DMV_BLOCK_TUNING=ON`; senza tale opzione il kernel rimane fissato a 256x32. Lo script non sovrascrive
i binari compilati da CLion.

## CLion - Program arguments (Python)

Usare `scripts/tune_blocking.py` con questa riga (la modalita' e' quella
con 40 thread complessivi, gia' utilizzata nei benchmark precedenti):

```text
scripts/tune_blocking.py --compiler /opt/gnu/14.3.0/bin/gcc --mpi-compiler /opt/openmpi/5.0.9/gnu/14.3.0/bin/mpicc --block-ns 64,128,256 --block-ks 8,16,32 --base-sizes 512,1024,2048 --ratios 1:1,3:1,1:2 --ks 3,6,8,20,32 --configs 2x2:10 --max-total-threads 40 --binding external --launcher-args "--use-hwthread-cpus --map-by ppr:2:package:PE=10 --bind-to hwthread -x OMP_PLACES=threads" --report-bindings --generator random --seed 42 --reps 20 --warmup 3 --trials 2 --omp-places threads --omp-proc-bind close --output results/blocking-tuning-40t-01
```

Lanciare su calcpar usando il medesimo ambiente GCC/Open MPI di CLion.
Questo script **esegue anche CMake**: non serve compilare manualmente 9 volte.
Se CLion fornisce un Python interpreter remoto, assicurarsi che Python,
CMake, `ctest` e `mpiexec` siano visibili nel suo ambiente.

Per vedere il piano senza compilare ne' modificare file, aggiungere `--dry-run`.

## Cosa viene confrontato

- **9 coppie**: BN=64/128/256 incrociati con BK=8/16/32.
- **2 kernel per coppia**: `multirow4_simd` originale e
  `multirow4_simd_blocked` (la stessa implementazione, con BN/BK definiti
  alla compilazione).
- **45 forme/dimensioni/k**, griglia MPI 2x2 e 10 thread per rank.
- **20 misure + 3 warmup** per esecuzione; **2 trial indipendenti** per caso.
- L'ordine delle varianti e quello dei casi sono pseudo-casuali e registrati.
- Ogni variante passa prima `test_core` (include confronto con oracolo seriale),
  poi le validazioni MPI con `--check` eseguite da `run_campaign.py`.

La coppia **BN=128, BK=16** e' il controllo, cioe' la versione gia' usata nella
campagna precedente. E' possibile cambiare `--ks` per includere altri valori
non presenti in `specialized`, ad esempio `3,6,7,8,12,20,24,32`.

## File prodotti

Cartella `results/blocking-tuning-40t-01/`:

- `classifica.csv`: speedup mediano, geometrico, numero di casi migliorati,
  peggior caso e speedup del compute per ogni BN/BK.
- `riepilogo_per_k.csv`: prestazioni di ogni BN/BK separate per ciascun k;
  **controllare soprattutto k=20 e k=32**.
- `confronti.csv`: per ogni matrice, k, griglia e coppia BN/BK, tempo medio
  MPI totale in ms, GFLOPS e tempo medio della fase compute.
- `bn128_bk16/summary.csv` ecc.: report e campioni completi della campagna;
  i `.log` delle singole invocazioni sono nelle sottocartelle `logs/`.
- `build_logs/`: log e comandi usati per configurazione CMake, build, test e
  campagna; `tuning_metadata.json` contiene i parametri sorgente/esperimento.

Per un confronto completo, fornire soprattutto **classifica.csv**,
**riepilogo_per_k.csv** e **confronti.csv**; per anomalie temporali anche i
`samples.csv` della variante specifica.

### Interpretazione

`speedup = tempo_multirow4_simd / tempo_multirow4_simd_blocked`.
Un valore >1 significa che la variante Blocked e' piu' veloce.
`time_saved_pct = (1 - tempo_blocked / tempo_originale)*100`.
`gflops_gain_pct = (speedup - 1)*100`.
**Non** scegliere soltanto la coppia con il GFLOPS massimo: confrontare mediana,
numero di casi migliorati, regolarita' su k=20/32 e peggioramento massimo.

I tempi in `summary.csv` sono quelli MPI+OpenMP e includono comunicazioni.
Per capire l'effetto *del kernel* controllare anche `compute_speedup`.
`validation=not_checked` nelle misure lunghe e' previsto: la verifica numerica
avviene nei test e nelle invocazioni preliminari `--check`.

### Riprendere un esperimento interrotto

Aggiungere `--resume` **solo se tutti gli altri parametri e i sorgenti sono
identici**. I casi completati vengono saltati. Se la variante che ha fallito
ha una cartella `bn.../` con risultati parziali, rinominare/spostare **solo
quella cartella** prima di rilanciare, per evitare di mischiare campioni.
