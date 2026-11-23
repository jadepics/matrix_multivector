cmake_minimum_required(VERSION 3.18)
project(matrix_multivector VERSION 1.0 LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(MPI REQUIRED COMPONENTS C)
find_package(OpenMP REQUIRED COMPONENTS C)
option(MV_NATIVE "Ottimizza per la CPU su cui si compila: server omogenei" OFF)
option(MV_VECTOR_REPORT "Genera un rapporto di vettorizzazione GCC" OFF)
option(MV_SANITIZE "Abilita AddressSanitizer e UndefinedBehaviorSanitizer" OFF)
option(MV_ENABLE_CUDA "Compila i kernel CUDA (richiede nvcc)" OFF)
if(MV_ENABLE_CUDA)
    # Imposta sm_75 prima di enable_language: CMake ne ha bisogno anche
    # durante il rilevamento del compilatore CUDA.
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 75)
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    # Quadro RTX 5000 = Turing / sm_75. Non dipendere dal default di nvcc.
    add_library(mvcuda STATIC src/cuda_baseline.cu src/cuda_block_per_row.cu src/cuda_shared_tiled.cu src/cuda_tensor_core.cu)
    target_include_directories(mvcuda PUBLIC include)
    target_link_libraries(mvcuda PUBLIC CUDA::cudart)
    set_target_properties(mvcuda PROPERTIES CUDA_STANDARD 14
        CUDA_STANDARD_REQUIRED YES CUDA_ARCHITECTURES "75")
    target_compile_options(mvcuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
endif()

# Configurazione definitiva del kernel: 256x32 anche con una vecchia cache
# CLion che contiene MV_BLOCK_N/MV_BLOCK_K del precedente tuning.
# Il tuning resta riproducibile, ma richiede MV_BLOCK_TUNING=ON esplicito.
option(MV_BLOCK_TUNING "Abilita varianti sperimentali del blocking" OFF)
if(MV_BLOCK_TUNING)
    set(MV_BLOCK_N "256" CACHE STRING "Blocco N sperimentale")
    set(MV_BLOCK_K "32" CACHE STRING "Blocco k sperimentale")
    foreach(parameter IN ITEMS MV_BLOCK_N MV_BLOCK_K)
        if(NOT "${${parameter}}" MATCHES "^[1-9][0-9]*$")
            message(FATAL_ERROR "${parameter} deve essere un intero positivo")
        endif()
    endforeach()
endif()


# Tuning riproducibile (punto 1). I default sono le misure precedenti:
# 8 righe per 17<=k<=24 e 6 righe per 25<=k<=32.
option(MV_REGISTER_TUNING "Permetti register tile sperimentali 4..8" OFF)
if(MV_REGISTER_TUNING)
    set(MV_REGISTER_ROWS_24 "8" CACHE STRING "Righe per k=17..24")
    set(MV_REGISTER_ROWS_32 "6" CACHE STRING "Righe per k=25..32")
    foreach(parameter IN ITEMS MV_REGISTER_ROWS_24 MV_REGISTER_ROWS_32)
        if(NOT "${${parameter}}" MATCHES "^[4-8]$")
            message(FATAL_ERROR "${parameter} richiede un intero tra 4 e 8")
        endif()
    endforeach()
endif()

# Pannelli M x N per il cache tiling (punto 4), separati dal blocking 256x32.
option(MV_CACHE_TUNING "Permetti cache tile sperimentali" OFF)
if(MV_CACHE_TUNING)
    set(MV_CACHE_TILE_M "16" CACHE STRING "Righe del pannello cache")
    set(MV_CACHE_TILE_N "64" CACHE STRING "Colonne N del pannello cache")
    if(NOT "${MV_CACHE_TILE_M}" MATCHES "^[1-9][0-9]*$" OR
       MV_CACHE_TILE_M LESS 4 OR MV_CACHE_TILE_M GREATER 64)
        message(FATAL_ERROR "MV_CACHE_TILE_M richiede un intero tra 4 e 64")
    endif()
    math(EXPR MV_CACHE_REMAINDER "${MV_CACHE_TILE_M} % 4")
    if(NOT MV_CACHE_REMAINDER EQUAL 0)
        message(FATAL_ERROR "MV_CACHE_TILE_M deve essere multiplo di 4")
    endif()
    if(NOT "${MV_CACHE_TILE_N}" MATCHES "^[1-9][0-9]*$")
        message(FATAL_ERROR "MV_CACHE_TILE_N deve essere positivo")
    endif()
endif()

# Variante sperimentale su tre livelli, distinta dal cache tiling monolivello.
# Le dimensioni di default sono nominali per k=32 e NON riservano cache.
option(MV_HIER_TUNING "Permetti tile gerarchici sperimentali" OFF)
if(MV_HIER_TUNING)
    set(MV_HIER_L1_M "32" CACHE STRING "Righe tile L1")
    set(MV_HIER_L1_N "48" CACHE STRING "Colonne tile L1")
    set(MV_HIER_L2_M "64" CACHE STRING "Righe tile L2")
    set(MV_HIER_L2_N "1344" CACHE STRING "Colonne tile L2")
    set(MV_HIER_L3_M "64" CACHE STRING "Righe tile L3")
    set(MV_HIER_L3_N "18752" CACHE STRING "Colonne tile L3")
    foreach(item IN ITEMS L1_M L1_N L2_M L2_N L3_M L3_N)
        if(NOT "${MV_HIER_${item}}" MATCHES "^[1-9][0-9]*$")
            message(FATAL_ERROR "MV_HIER_${item} deve essere un intero positivo")
        endif()
    endforeach()
    math(EXPR MV_HIER_REMAINDER "${MV_HIER_L1_M} % 4")
    if(NOT MV_HIER_REMAINDER EQUAL 0 OR MV_HIER_L1_M GREATER 64 OR
       MV_HIER_L1_M GREATER MV_HIER_L2_M OR
       MV_HIER_L2_M GREATER MV_HIER_L3_M OR MV_HIER_L1_N GREATER MV_HIER_L2_N OR
       MV_HIER_L2_N GREATER MV_HIER_L3_N)
        message(FATAL_ERROR "Gerarchia non valida: L1 <= L2 <= L3; L1_M multiplo di 4")
    endif()
endif()

add_library(mvcore
    src/common.c src/partition.c src/grid.c src/matgen.c src/tensor_core_data.c
    src/kernel.c src/kernel_register_tiled.c src/kernel_register_cache.c
    src/kernel_register_cache_hierarchy.c
    src/kernel_transposed_multirow.c src/serial.c src/mvm.c src/options.c
    src/validate.c src/benchmark.c)
target_include_directories(mvcore PUBLIC include)
target_link_libraries(mvcore PUBLIC MPI::MPI_C OpenMP::OpenMP_C m)
if(MV_ENABLE_CUDA)
    target_compile_definitions(mvcore PUBLIC MV_ENABLE_CUDA=1)
    target_link_libraries(mvcore PUBLIC mvcuda)
endif()
target_compile_options(mvcore PRIVATE -Wall -Wextra -Wpedantic)
# Di norma si usano le costanti definitive 256x32 in kernel.c.
# Soltanto il vecchio esperimento di tuning puo' sovrascriverle.
if(MV_BLOCK_TUNING)
    target_compile_definitions(mvcore PRIVATE
        MV_BLOCK_N=${MV_BLOCK_N}
        MV_BLOCK_K=${MV_BLOCK_K})
endif()


if(MV_REGISTER_TUNING)
    target_compile_definitions(mvcore PRIVATE
        MV_REGISTER_ROWS_24=${MV_REGISTER_ROWS_24}
        MV_REGISTER_ROWS_32=${MV_REGISTER_ROWS_32})
endif()
if(MV_CACHE_TUNING)
    target_compile_definitions(mvcore PRIVATE
        MV_CACHE_TILE_M=${MV_CACHE_TILE_M}
        MV_CACHE_TILE_N=${MV_CACHE_TILE_N})
endif()

if(MV_HIER_TUNING)
    target_compile_definitions(mvcore PRIVATE
        MV_HIER_L1_M=${MV_HIER_L1_M} MV_HIER_L1_N=${MV_HIER_L1_N}
        MV_HIER_L2_M=${MV_HIER_L2_M} MV_HIER_L2_N=${MV_HIER_L2_N}
        MV_HIER_L3_M=${MV_HIER_L3_M} MV_HIER_L3_N=${MV_HIER_L3_N})
endif()

if(MV_NATIVE)
    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(mvcore PRIVATE -march=native)
    else()
        message(FATAL_ERROR "MV_NATIVE richiede GCC o Clang")
    endif()
endif()
if(CMAKE_C_COMPILER_ID STREQUAL "GNU")
    # Il seriale resta un riferimento scalare, con ordine della somma esplicito.
    set_source_files_properties(src/serial.c PROPERTIES
        COMPILE_OPTIONS "-fno-tree-vectorize;-ffp-contract=off")
    if(MV_VECTOR_REPORT)
        set_source_files_properties(src/kernel.c src/kernel_register_tiled.c
            src/kernel_register_cache.c src/kernel_register_cache_hierarchy.c
            src/kernel_transposed_multirow.c PROPERTIES
            COMPILE_OPTIONS "-fopt-info-vec-optimized;-fopt-info-vec-missed")
    endif()
elseif(MV_VECTOR_REPORT)
    message(FATAL_ERROR "MV_VECTOR_REPORT e' implementato per GCC")
endif()
# Non abilitiamo -ffast-math: la correttezza numerica deve rimanere verificabile.
if(MV_SANITIZE)
    target_compile_options(mvcore PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(mvcore PUBLIC -fsanitize=address,undefined)
endif()

add_executable(mvm src/main.c)
target_link_libraries(mvm PRIVATE mvcore)
target_compile_options(mvm PRIVATE -Wall -Wextra -Wpedantic)

include(CTest)
if(BUILD_TESTING)
    add_executable(test_cuda_fp32_data tests/test_cuda_fp32_data.c)
    target_link_libraries(test_cuda_fp32_data PRIVATE mvcore)
    add_test(NAME cuda_fp32_data COMMAND test_cuda_fp32_data)
    add_executable(test_cuda_fp32_options tests/test_cuda_fp32_options.c)
    target_link_libraries(test_cuda_fp32_options PRIVATE mvcore)
    add_test(NAME cuda_fp32_options COMMAND test_cuda_fp32_options)
    add_executable(test_tensor_core_options tests/test_tensor_core_options.c)
    target_link_libraries(test_tensor_core_options PRIVATE mvcore)
    add_test(NAME tensor_core_options COMMAND test_tensor_core_options)
    add_executable(test_tensor_core_data tests/test_tensor_core_data.c)
    target_link_libraries(test_tensor_core_data PRIVATE mvcore)
    add_test(NAME tensor_core_data COMMAND test_tensor_core_data)
    add_executable(test_register_tiled tests/test_register_tiled.c)
    target_link_libraries(test_register_tiled PRIVATE mvcore)
    target_compile_options(test_register_tiled PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME register_tiled COMMAND test_register_tiled)
    set_tests_properties(register_tiled PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2" TIMEOUT 120)

    add_executable(test_memory_kernels tests/test_memory_kernels.c)
    target_link_libraries(test_memory_kernels PRIVATE mvcore)
    target_compile_options(test_memory_kernels PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME memory_kernels COMMAND test_memory_kernels)
    set_tests_properties(memory_kernels PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2" TIMEOUT 180)

    add_executable(test_core tests/test_core.c)
    target_link_libraries(test_core PRIVATE mvcore)
    target_compile_options(test_core PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME core COMMAND test_core)
    set_tests_properties(core PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2")
    # Q=1 non esegue MPI_Reduce, ma condivide il buffer locale con Y.
    # Controllo sia il nuovo percorso che la riduzione per Q>1.
    add_executable(test_q1_reduce tests/test_q1_reduce.c)
    target_link_libraries(test_q1_reduce PRIVATE mvcore)
    target_compile_options(test_q1_reduce PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME q1_reduce_single COMMAND test_q1_reduce)
    set_tests_properties(q1_reduce_single PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2" TIMEOUT 60)
    if(MPIEXEC_EXECUTABLE)
        add_test(NAME q1_reduce_mpi_2
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
                ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_q1_reduce> ${MPIEXEC_POSTFLAGS} row)
        add_test(NAME q2_reduce_control
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
                ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_q1_reduce> ${MPIEXEC_POSTFLAGS} column)
        set_tests_properties(q1_reduce_mpi_2 q2_reduce_control PROPERTIES
            PROCESSORS 2 TIMEOUT 60 ENVIRONMENT "OMP_NUM_THREADS=2")
        add_executable(test_reordered tests/test_reordered.c)
        target_link_libraries(test_reordered PRIVATE mvcore)
        target_compile_options(test_reordered PRIVATE -Wall -Wextra -Wpedantic)
        add_test(NAME mpi_uneven
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 6
                ${MPIEXEC_PREFLAGS} $<TARGET_FILE:mvm> ${MPIEXEC_POSTFLAGS}
                --M 7 --N 10 --k 13 --P 2 --Q 3 --threads 1
                --warmup 1 --reps 3 --check)
        set_tests_properties(mpi_uneven PROPERTIES PROCESSORS 6 TIMEOUT 60)
        add_test(NAME mpi_reordered
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 6
                ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_reordered> ${MPIEXEC_POSTFLAGS})
        set_tests_properties(mpi_reordered PROPERTIES PROCESSORS 6 TIMEOUT 60)
        if(MV_ENABLE_CUDA)
            foreach(cuda_kernel IN ITEMS cuda_baseline cuda_block_per_row cuda_shared_tiled)
                add_test(NAME mpi_${cuda_kernel}_fp32_uneven
                    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4
                        ${MPIEXEC_PREFLAGS} $<TARGET_FILE:mvm> ${MPIEXEC_POSTFLAGS}
                        --M 11 --N 13 --k 37 --P 2 --Q 2 --threads 1
                        --kernel ${cuda_kernel} --cuda-precision fp32
                        --cuda-inputs fp16-exact --warmup 1 --reps 3 --check)
                set_tests_properties(mpi_${cuda_kernel}_fp32_uneven PROPERTIES
                    PROCESSORS 4 TIMEOUT 120)
            endforeach()
            add_test(NAME mpi_cuda_uneven
                COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:mvm> ${MPIEXEC_POSTFLAGS}
                    --M 11 --N 13 --k 3 --P 2 --Q 2 --threads 1
                    --kernel cuda_baseline --warmup 1 --reps 3 --check)
            set_tests_properties(mpi_cuda_uneven PROPERTIES PROCESSORS 4 TIMEOUT 120)
            add_test(NAME mpi_cuda_block_per_row_uneven
                COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:mvm> ${MPIEXEC_POSTFLAGS}
                    --M 11 --N 13 --k 37 --P 2 --Q 2 --threads 1
                    --kernel cuda_block_per_row --cuda-threads 256
                    --warmup 1 --reps 3 --check)
            set_tests_properties(mpi_cuda_block_per_row_uneven PROPERTIES PROCESSORS 4 TIMEOUT 120)
            add_test(NAME mpi_cuda_shared_tiled_uneven
                COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:mvm> ${MPIEXEC_POSTFLAGS}
                    --M 11 --N 13 --k 37 --P 2 --Q 2 --threads 1
                    --kernel cuda_shared_tiled --cuda-tile-m 16 --cuda-tile-n 64 --cuda-tile-k 8
                    --warmup 1 --reps 3 --check)
            set_tests_properties(mpi_cuda_shared_tiled_uneven PROPERTIES PROCESSORS 4 TIMEOUT 120)
            add_test(NAME mpi_cuda_tensor_core_uneven
                COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:mvm> ${MPIEXEC_POSTFLAGS}
                    --M 11 --N 13 --k 37 --P 2 --Q 2 --threads 1
                    --kernel cuda_tensor_core --generator random
                    --warmup 1 --reps 3 --check)
            set_tests_properties(mpi_cuda_tensor_core_uneven PROPERTIES PROCESSORS 4 TIMEOUT 120)
        endif()
    endif()
    if(MV_ENABLE_CUDA)
        add_executable(test_cuda_fp32 tests/test_cuda_fp32.c)
        target_link_libraries(test_cuda_fp32 PRIVATE mvcore)
        target_compile_options(test_cuda_fp32 PRIVATE -Wall -Wextra -Wpedantic)
        add_test(NAME cuda_fp32_kernels COMMAND test_cuda_fp32)
        set_tests_properties(cuda_fp32_kernels PROPERTIES TIMEOUT 180)
        add_executable(test_cuda_baseline tests/test_cuda_baseline.c)
        target_link_libraries(test_cuda_baseline PRIVATE mvcore)
        target_compile_options(test_cuda_baseline PRIVATE -Wall -Wextra -Wpedantic)
        add_test(NAME cuda_baseline COMMAND test_cuda_baseline)
        set_tests_properties(cuda_baseline PROPERTIES TIMEOUT 120)
        add_executable(test_cuda_block_per_row tests/test_cuda_block_per_row.c)
        target_link_libraries(test_cuda_block_per_row PRIVATE mvcore)
        target_compile_options(test_cuda_block_per_row PRIVATE -Wall -Wextra -Wpedantic)
        add_test(NAME cuda_block_per_row COMMAND test_cuda_block_per_row)
        set_tests_properties(cuda_block_per_row PROPERTIES TIMEOUT 120)
        add_executable(test_cuda_tensor_core tests/test_cuda_tensor_core.c)
        target_link_libraries(test_cuda_tensor_core PRIVATE mvcore)
        target_compile_options(test_cuda_tensor_core PRIVATE -Wall -Wextra -Wpedantic)
        add_test(NAME cuda_tensor_core COMMAND test_cuda_tensor_core)
        set_tests_properties(cuda_tensor_core PROPERTIES TIMEOUT 120)
        add_executable(test_cuda_shared_tiled tests/test_cuda_shared_tiled.c)
        target_link_libraries(test_cuda_shared_tiled PRIVATE mvcore)
        target_compile_options(test_cuda_shared_tiled PRIVATE -Wall -Wextra -Wpedantic)
        add_test(NAME cuda_shared_tiled COMMAND test_cuda_shared_tiled)
        set_tests_properties(cuda_shared_tiled PROPERTIES TIMEOUT 120)
    endif()
endif()
