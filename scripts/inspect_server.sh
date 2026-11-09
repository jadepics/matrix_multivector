#!/usr/bin/env bash
# Informazioni necessarie per scegliere dimensioni, processi, thread e GPU.
# Non cambia alcuna configurazione del server.
set -u
uname -srm
if command -v lscpu >/dev/null 2>&1; then lscpu; fi
if command -v free >/dev/null 2>&1; then free -h; fi
if command -v mpicc >/dev/null 2>&1; then mpicc -show; fi
if command -v mpiexec >/dev/null 2>&1; then mpiexec --version; fi
if command -v cmake >/dev/null 2>&1; then cmake --version; fi
if command -v nvcc >/dev/null 2>&1; then nvcc --version; fi
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total --format=csv
else
    echo "nvidia-smi non disponibile nell'ambiente corrente."
fi
