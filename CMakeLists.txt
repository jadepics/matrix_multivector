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


add_library(mvcore
    src/common.c src/partition.c src/grid.c src/matgen.c
    src/kernel.c src/serial.c src/mvm.c src/options.c
    src/validate.c src/benchmark.c)
target_include_directories(mvcore PUBLIC include)
target_link_libraries(mvcore PUBLIC MPI::MPI_C OpenMP::OpenMP_C m)
target_compile_options(mvcore PRIVATE -Wall -Wextra -Wpedantic)
# Di norma si usano le costanti definitive 256x32 in kernel.c.
# Soltanto il vecchio esperimento di tuning puo' sovrascriverle.
if(MV_BLOCK_TUNING)
    target_compile_definitions(mvcore PRIVATE
        MV_BLOCK_N=${MV_BLOCK_N}
        MV_BLOCK_K=${MV_BLOCK_K})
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
        set_source_files_properties(src/kernel.c PROPERTIES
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
    add_executable(test_core tests/test_core.c)
    target_link_libraries(test_core PRIVATE mvcore)
    target_compile_options(test_core PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME core COMMAND test_core)
    set_tests_properties(core PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2")
    if(MPIEXEC_EXECUTABLE)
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
    endif()
endif()
