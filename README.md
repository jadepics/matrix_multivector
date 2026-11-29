# Multivector — prodotto matrice–multivettore parallelo

**Multivector** è un'applicazione in C11 e CUDA per il calcolo distribuito del prodotto tra una matrice densa e un multivettore. Il progetto combina **MPI** per la distribuzione dei dati e le comunicazioni, **OpenMP** per il calcolo locale su CPU e **CUDA** per l'esecuzione alternativa su GPU.

L'obiettivo progettuale è mantenere **un unico modello di decomposizione MPI** e studiare come differenti organizzazioni del prodotto locale — parallelizzazione, vettorizzazione, blocking, gerarchia di memoria e precisione numerica — influenzino l'esecuzione. Sono implementati **15 kernel OpenMP e 4 kernel CUDA**; di seguito sono descritti i percorsi principali e l'evoluzione delle loro strategie, senza riportare i risultati delle campagne sperimentali.

## 1. Definizione del problema

Date una matrice densa $A \in \mathbb{R}^{M\times N}$ e un multivettore $X \in \mathbb{R}^{N\times k}$, il programma calcola:

$$
Y=AX,\qquad Y\in\mathbb{R}^{M\times k},\qquad
Y_{i,c}=\sum_{j=0}^{N-1} A_{i,j}X_{j,c}.
$$

$M$ e $N$ definiscono la matrice, mentre $k$ è il numero di vettori elaborati contemporaneamente. Il lavoro aritmetico convenzionale è pari a $2MNk$ operazioni floating-point. Le dimensioni e il kernel vengono scelti all'avvio: l'implementazione gestisce anche valori di $k$ e dimensioni non multipli delle ampiezze dei blocchi.

I dati sono memorizzati in array contigui **row-major**. Il percorso CPU opera in **FP64**; i tre kernel CUDA convenzionali supportano **FP64 o FP32**; il percorso **Tensor Core** usa invece input FP16 e accumulazione/output FP32.

## 2. Organizzazione distribuita con MPI

I processi MPI formano una **griglia cartesiana bidimensionale $P\times Q$**, con $P\cdot Q$ uguale al numero di processi avviati. La matrice $A$ viene suddivisa in blocchi $A_{ij}$: le righe sono ripartite lungo $P$, le colonne lungo $Q$. La partizione gestisce anche divisioni non esatte, distribuendo le righe e le colonne residue fra i primi blocchi.

Il multivettore $X$ viene partizionato coerentemente con le colonne di $A$. Ciascun processo della riga cartesiana iniziale genera il blocco $X_j$ associato alla propria colonna; non è necessario costruire l'intera matrice globale su un singolo processo.

Il calcolo distribuito segue tre fasi:

1. **Distribuzione** — `MPI_Bcast` rende disponibile $X_j$ a tutti i processi della stessa colonna MPI.
2. **Prodotto locale** — ogni processo calcola $Y_{ij}^{\mathrm{partial}}=A_{ij}X_j$ con il kernel OpenMP oppure CUDA selezionato.
3. **Aggregazione** — se $Q>1$, `MPI_Reduce` somma i contributi dei processi della stessa riga; il blocco finale di $Y$ risiede sulla **colonna cartesiana 0**. Se $Q=1$, la riduzione è superflua e il risultato locale viene utilizzato direttamente.

La topologia utilizza `MPI_Cart_create` e comunicatori derivati con `MPI_Cart_sub`, senza assumere che il *world rank* coincida con le coordinate cartesiane. Le comunicazioni sono eseguite dal thread principale (`MPI_THREAD_FUNNELED`); i kernel locali non modificano questo protocollo.

## 3. Parallelizzazione e sviluppo dei kernel OpenMP

All'interno di ogni processo MPI, OpenMP assegna a thread distinti righe o gruppi di righe del blocco locale, generalmente con `schedule(static)`. Ogni thread aggiorna una porzione disgiunta di $Y$: **non sono necessarie operazioni atomiche** sulle somme locali.

Le implementazioni CPU sono nate per passi successivi. Le varianti intermedie rimangono selezionabili, mentre i nove kernel seguenti rappresentano le principali scelte progettuali descritte nella relazione.

### 3.1 Baseline e specializzazione

La prima fase ha introdotto una parallelizzazione semplice delle righe, poi la SIMD esplicita e la specializzazione rispetto al numero di vettori $k$.

- **`baseline`** — distribuisce le righe tra i thread OpenMP e aggiorna le $k$ componenti dell'output per ogni coefficiente della matrice; non richiede direttive SIMD esplicite.
- **`specialized`** — utilizza accumulatori locali e funzioni generate per $k\in\{3,6,8,20,32\}$, con cicli SIMD di ampiezza nota; per altri valori di $k$ usa il percorso SIMD generico.

### 3.2 Famiglia Register Tiled: registri e cache

La fase successiva punta al **riutilizzo degli elementi di $X$ tra più righe** di $A$, distinguendo accumulatori mantenuti nei registri e accumulatori organizzati in pannelli di memoria.

- **`register_tiled`** — elabora gruppi di righe con accumulatori vettoriali mantenuti durante la riduzione; su hardware compatibile utilizza istruzioni **AVX-512/FMA**.
- **`register_tiled_cache`** — aggiunge pannelli di righe e blocchi lungo $N$ per riutilizzare $X$, conservando le somme parziali in un array locale e scrivendo $Y$ al termine del pannello.
- **`register_tiled_cache_hierarchy`** — estende il blocking a tre livelli annidati, dimensionati in riferimento alle capacità nominali **L1, L2 e L3**; i tile orientano gli accessi, ma non riservano né garantiscono la permanenza dei dati in cache.

I microkernel specifici AVX-512 di questa famiglia sono previsti per $k\leq32$; per valori maggiori o su hardware non compatibile vengono utilizzati percorsi alternativi. La variante gerarchica resta distinta da quella monolivello per consentirne il confronto.

### 3.3 Famiglia Multirow: riutilizzo tra righe e blocking

Le prime varianti `multirow2`, `multirow4` e `multirow4_simd` hanno introdotto il calcolo simultaneo di più righe e la SIMD sulle componenti di $X$. Le versioni successive combinano questa idea con il **blocking delle dimensioni $N$ e $k$**.

- **`multirow4_simd_blocked`** — elabora quattro righe per gruppo, con blocchi lungo $N$ e $k$ e accumulatori locali; fra blocchi successivi di $N$ conserva le somme parziali nel buffer $Y$.
- **`multirow4_simd_blocked_acc`** — mantiene gli accumulatori attraverso tutti i blocchi di $N$ relativi allo stesso blocco di $k$, scrivendo il risultato una volta sola alla fine.

Le due versioni condividono il raggruppamento di righe e la SIMD, ma differiscono nell'**ordine dei cicli e nella durata degli accumulatori**. I blocchi residui sono gestiti senza richiedere padding dei dati CPU.

### 3.4 Famiglia Transposed Dot: accessi contigui lungo la riduzione

Una diversa linea di sviluppo riorganizza il multivettore in una copia trasposta $X^T$, così che i prodotti scalari leggano in modo contiguo i dati lungo $N$. La copia è preparata **prima delle invocazioni temporizzate** e distribuita direttamente con `MPI_Bcast` in luogo del blocco non trasposto; il costo e la memoria della preparazione restano distinti dal calcolo ripetuto.

- **`transposed_dot_simd_multiacc`** — percorre una riga di $A$ calcolando contemporaneamente fino a quattro prodotti scalari, con riduzioni SIMD indipendenti lungo $N$.
- **`transposed_dot_simd_multirow4`** — estende il riutilizzo di $X^T$ a quattro righe di $A$ e più accumulatori vettoriali, con un percorso AVX-512/FMA quando disponibile.

Le versioni iniziali `transposed_dot_simd` e `transposed_dot_simd_multirow2` rimangono disponibili. Se $X$ cambia tra due invocazioni, anche la sua copia trasposta deve essere aggiornata.

## 4. Esecuzione locale con CUDA

CUDA sostituisce **solo il prodotto locale**: partizione MPI, broadcast del multivettore ed eventuale riduzione dei risultati rimangono invariati. Le quattro implementazioni sperimentano diversi modi di distribuire il lavoro tra thread e warp e di riutilizzare gli operandi.

- **`cuda_baseline`** — assegna ogni elemento di $Y$ a un thread CUDA, che percorre sequenzialmente la dimensione locale di riduzione $N$.
- **`cuda_block_per_row`** — assegna una riga di $Y$ a un blocco CUDA; le lane collaborano alle somme mediante *warp shuffle* e memoria condivisa per combinare i contributi dei diversi warp.
- **`cuda_shared_tiled`** — suddivide il prodotto in tile di $A$, $X$ e $Y$; i thread caricano cooperativamente gli operandi in **shared memory**, li riutilizzano e accumulano in registri.
- **`cuda_tensor_core`** — sfrutta le operazioni **WMMA** dei Tensor Core su frammenti matriciali, con input **FP16**, accumulazione e output **FP32**, padding dei tile e predisposizione del layout di $X$.

Nei percorsi CUDA il contesto, le allocazioni, gli stream e gli eventi vengono mantenuti tra le invocazioni. Il blocco di $A$ è trasferito sul dispositivo durante la preparazione; a ogni invocazione vengono trasferiti $X$ verso la GPU e $Y$ verso l'host, prima dell'eventuale `MPI_Reduce`. Nel percorso Tensor Core è presente anche una fase di *packing* del multivettore.

I tre kernel convenzionali supportano sia FP64 sia FP32. **Tensor Core è un percorso numerico distinto**, non una versione a parità di precisione dei kernel FP64: gli input sono generati direttamente in formato FP16 e la verifica utilizza un riferimento costruito dagli stessi valori.

## 5. Generazione dei dati, validazione e misure

Gli input possono essere generati tramite formule deterministiche, valori pseudocasuali riproducibili (`--seed`) oppure un piccolo esempio con risultato noto. La generazione dipende dalle **coordinate globali**, così ogni processo costruisce soltanto i propri dati locali.

Con `--check`, i blocchi finali di $Y$ vengono raccolti tramite `MPI_Gatherv` e confrontati con un **riferimento seriale indipendente**. La verifica utilizza la norma di Frobenius e tolleranze assolute/relative appropriate alla precisione, oltre a controlli sui valori non finiti. La validazione è separata dalla regione temporizzata; quando viene limitata dal costo del riferimento seriale, non deve essere considerata equivalente a un controllo completo.

Il programma permette *warm-up* e ripetizioni, distingue il tempo complessivo dalle fasi di comunicazione e calcolo e può esportare **riepiloghi e campioni CSV**. Sul percorso CUDA sono disponibili misure separate di trasferimenti, kernel e, per Tensor Core, preparazione di $X$. Le attività di inizializzazione e preprocessing sono tenute distinte dalle invocazioni ripetute.

## 6. Compilazione ed esecuzione

Sono necessari **CMake 3.18+**, un compilatore C con supporto OpenMP e un'implementazione MPI. Il percorso GPU richiede inoltre **CUDA Toolkit**, `nvcc` e una GPU compatibile. Gli script per campagne e autotuning usano Python 3.

Dalla directory principale del progetto, su una macchina configurata con MPI/OpenMP:

```bash
# CPU
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel

# CPU + CUDA (target originario: NVIDIA Turing, sm_75)
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release \
  -DMV_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build-cuda --parallel
```

Per una compilazione ottimizzata sulla CPU del server è disponibile `-DMV_NATIVE=ON`. Il progetto comprende anche un `Makefile` alternativo. Con **CLion e toolchain remota**, compilazione ed esecuzione devono riferirsi ai percorsi presenti sul server: `build/` e `build-cuda/` sono quelli degli esempi, non necessariamente quelli scelti dall'IDE.

**Esempio MPI + OpenMP**, con partizione non uniforme e verifica del risultato:

```bash
mpiexec -n 6 ./build/mvm \
  --M 7 --N 10 --k 13 --P 2 --Q 3 --threads 1 \
  --kernel transposed_dot_simd_multirow4 \
  --generator random --seed 42 \
  --warmup 3 --reps 20 --check --print-grid --breakdown
```

**Esempio CUDA**, utilizzando un processo e il kernel Shared Tiled:

```bash
mpiexec -n 1 ./build-cuda/mvm \
  --M 256 --N 256 --k 13 --P 1 --Q 1 --threads 1 \
  --kernel cuda_shared_tiled --cuda-device 0 \
  --warmup 3 --reps 20 --check --breakdown
```

Per selezionare un'altra implementazione si cambia `--kernel`; per i kernel CUDA convenzionali è disponibile anche `--cuda-precision fp32`. L'opzione `--cuda-tile-m`/`--cuda-tile-k` seleziona le geometrie Tensor Core ammesse. Il numero di processi `-n` deve sempre essere uguale a $P\cdot Q$.

```bash
# Elenco completo delle opzioni
./build/mvm --help

# Test della build CPU (inclusi quelli MPI, se supportati dal launcher)
ctest --test-dir build --output-on-failure

# Test della build GPU, su una macchina con CUDA disponibile
ctest --test-dir build-cuda --output-on-failure
```

## 7. Struttura del repository

- `src/` e `include/`: implementazione del calcolo distribuito, kernel CPU/GPU, interfacce e validazione.
- `tests/`: test funzionali e numerici, inclusi casi MPI e CUDA.
- `scripts/`: automazione delle campagne, autotuning e analisi delle misure.
- `CMakeLists.txt` e `Makefile`: compilazione e configurazioni sperimentali.

Le strategie di calcolo locali sono **intercambiabili senza modificare il modello MPI**, rendendo il progetto una base comune per studiare differenti organizzazioni del prodotto matrice–multivettore su CPU e GPU.
