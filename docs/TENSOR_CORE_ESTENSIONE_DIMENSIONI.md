# Estensione Tensor Core: matrici rettangolari e k elevati

Questa patch aggiorna **soltanto gli script Python** per estendere il
protocollo sperimentale del kernel `cuda_tensor_core` FP16/FP32. Non modifica
il kernel, i tre kernel FP64, CMake o la configurazione CUDA.

## Che cosa NON era stato provato prima

Il tuning precedente ha analizzato solo `M=N=4096` e `k=3,6,8,13,20,32,37`.
Il preset `full` della campagna aveva forme rettangolari 4:1 e 1:4,
non i rapporti esatti `M=3N` e `N=2M`.

## Nuovo autotuning globale

Configurazione CLion di tipo Python, eseguibile `/usr/bin/python3`,
working directory radice del progetto `multivector`:

```text
scripts/tune_cuda_tensor_core.py --binary ./cmake-build-release-server-mpi/mvm --output /home/gpica/tc_tuning_extended --shapes 4096x4096,6144x2048,2048x4096 --k-values 3,6,8,13,20,32,37,64,128,256 --trials 5 --reps 20 --warmup 3
```

Tre forme MxN x dieci k x tre geometrie WMMA x cinque prove indipendenti
= **450 esecuzioni / 9000 campioni** (oltre al preflight di correttezza).
L'autotuner calcola **un solo score geometrico** sulle 30 combinazioni M,N,k
con peso uniforme per combinazione; `tensor_core_tuning_summary.csv`
include M,N,k e un tempo operativo GPU (`pack_X + WMMA`).

Le tre geometrie restano `32x8x16`, `16x16x16`, `8x32x16`. Non viene scelto un
tile diverso per ciascun k. `--shapes` e' facoltativo: senza il flag vale
il comportamento originale con `--M`, `--N`, entrambi default 4096.
`--k-values` era gia' presente e ora e' applicato a tutte le forme richieste.

## Nuova campagna completa

Dopo aver letto il vincitore del tuning, configurare `--tile-m` e `--tile-k`
coerentemente. Se conferma `32x8x16`, in CLion:

```text
scripts/run_tensor_core_campaign.py --binary ./cmake-build-release-server-mpi/mvm --output /home/gpica/tc_full_extended --preset full --extra-shapes 6144x2048,2048x4096 --extra-k-values 64,128,256 --tile-m 32 --tile-k 8 --trials 5 --reps 20 --warmup 3
```

Il preset originale contiene 10 forme e 7 k; con le aggiunte si ottengono
**12 forme x 10 k x 5 prove = 600 lanci / 12.000 campioni**.
`--extra-shapes` e `--extra-k-values` **aggiungono** al preset senza
rimuovere i casi precedenti. In caso di forma/k gia' presente, la campagna
lo include una volta sola.

La campagna continua a supportare `--resume` con identici parametri e
binario; usare una **nuova cartella --output** per non mescolare risultati
vecchi e nuovi. Rileva tempi H2D, pack X, WMMA, D2H, tempo totale, GFLOPS
utili ed errori sui casi validati serialmente. Per casi grandi il criterio
`--check-max-flops` puo' marcare `preflight_only`: non e' una validazione
FP64 completa. Le misure usano P=Q=1, quindi non misurano latenza di rete MPI.

## Verifica rapida del funzionamento degli script

Prima della campagna completa, si possono usare `--trials 1 --reps 2` e
una cartella `--output` differente. Non considerare tali misure una campagna
prestazionale finale.

## Nota sui k elevati

Il percorso WMMA mantiene una profondita' di riduzione (N) e usa il padding
su k, per cui `k=64,128,256` e' supportato dal progetto; cresce pero' il
numero di tile di output, il costo del packing di X e la memoria richiesta.
Il solo numero di elementi utili M*N*k resta la base dei GFLOPS riportati.
