# Percorso alternativo per chi usa un progetto Makefile in CLion.
# CMake e questo Makefile compilano GLI STESSI sorgenti.
MPICC ?= mpicc
NVCC ?= nvcc
CUDA ?= 0
ifeq ($(CUDA),1)
BUILD ?= build-make-cuda
else
BUILD ?= build-make
endif
CFLAGS ?= -O3 -g -std=c11 -Wall -Wextra -Wpedantic
CPPFLAGS += -Iinclude
CFLAGS += -fopenmp
LDLIBS += -fopenmp -lm
ifeq ($(NATIVE),1)
CFLAGS += -march=native
endif

SOURCES = common partition grid matgen kernel kernel_register_tiled serial mvm options validate benchmark
OBJECTS = $(addprefix $(BUILD)/,$(addsuffix .o,$(SOURCES)))
ifeq ($(CUDA),1)
# La versione CUDA resta opt-in e usa l'architettura della Quadro RTX 5000.
CUDA_HOME ?= $(shell dirname $$(dirname $$(readlink -f $$(command -v $(NVCC)))))
CPPFLAGS += -DMV_ENABLE_CUDA=1
OBJECTS += $(BUILD)/cuda_baseline.o $(BUILD)/cuda_block_per_row.o $(BUILD)/cuda_shared_tiled.o
LDLIBS += -L$(CUDA_HOME)/lib64 -Wl,-rpath,$(CUDA_HOME)/lib64 -lcudart -lstdc++
endif
DEPS = $(OBJECTS:.o=.d) $(BUILD)/main.d $(BUILD)/test_core.d $(BUILD)/test_reordered.d $(BUILD)/test_cuda_baseline.d $(BUILD)/test_cuda_block_per_row.d $(BUILD)/test_cuda_shared_tiled.d

.PHONY: all clean test
all: $(BUILD)/mvm

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/%.o: src/%.c | $(BUILD)
	$(MPICC) $(CPPFLAGS) $(CFLAGS) -MMD -MP -c $< -o $@

$(BUILD)/cuda_baseline.o: src/cuda_baseline.cu include/cuda_baseline.h include/cuda_block_per_row.h src/cuda_block_per_row_internal.cuh src/cuda_shared_tiled_internal.cuh include/cuda_shared_tiled.h | $(BUILD)
	$(NVCC) -O3 -std=c++14 -arch=sm_75 -Iinclude -c $< -o $@

$(BUILD)/cuda_block_per_row.o: src/cuda_block_per_row.cu src/cuda_block_per_row_internal.cuh | $(BUILD)
	$(NVCC) -O3 -std=c++14 -arch=sm_75 -Iinclude -c $< -o $@

$(BUILD)/cuda_shared_tiled.o: src/cuda_shared_tiled.cu src/cuda_shared_tiled_internal.cuh | $(BUILD)
	$(NVCC) -O3 -std=c++14 -arch=sm_75 -Iinclude -c $< -o $@

$(BUILD)/serial.o: src/serial.c | $(BUILD)
	$(MPICC) $(CPPFLAGS) $(CFLAGS) -fno-tree-vectorize -ffp-contract=off -MMD -MP -c $< -o $@

$(BUILD)/test_core.o: tests/test_core.c | $(BUILD)
	$(MPICC) $(CPPFLAGS) $(CFLAGS) -MMD -MP -c $< -o $@

$(BUILD)/test_reordered.o: tests/test_reordered.c | $(BUILD)
	$(MPICC) $(CPPFLAGS) $(CFLAGS) -MMD -MP -c $< -o $@

$(BUILD)/mvm: $(OBJECTS) $(BUILD)/main.o
	$(MPICC) $(CFLAGS) $^ $(LDLIBS) -o $@

$(BUILD)/test_core: $(OBJECTS) $(BUILD)/test_core.o
	$(MPICC) $(CFLAGS) $^ $(LDLIBS) -o $@

$(BUILD)/test_reordered: $(OBJECTS) $(BUILD)/test_reordered.o
	$(MPICC) $(CFLAGS) $^ $(LDLIBS) -o $@

ifeq ($(CUDA),1)
$(BUILD)/test_cuda_baseline.o: tests/test_cuda_baseline.c | $(BUILD)
	$(MPICC) $(CPPFLAGS) $(CFLAGS) -MMD -MP -c $< -o $@

$(BUILD)/test_cuda_baseline: $(OBJECTS) $(BUILD)/test_cuda_baseline.o
	$(MPICC) $(CFLAGS) $^ $(LDLIBS) -o $@

$(BUILD)/test_cuda_block_per_row.o: tests/test_cuda_block_per_row.c | $(BUILD)
	$(MPICC) $(CPPFLAGS) $(CFLAGS) -MMD -MP -c $< -o $@

$(BUILD)/test_cuda_block_per_row: $(OBJECTS) $(BUILD)/test_cuda_block_per_row.o
	$(MPICC) $(CFLAGS) $^ $(LDLIBS) -o $@

$(BUILD)/test_cuda_shared_tiled.o: tests/test_cuda_shared_tiled.c | $(BUILD)
	$(MPICC) $(CPPFLAGS) $(CFLAGS) -MMD -MP -c $< -o $@

$(BUILD)/test_cuda_shared_tiled: $(OBJECTS) $(BUILD)/test_cuda_shared_tiled.o
	$(MPICC) $(CFLAGS) $^ $(LDLIBS) -o $@

.PHONY: test_cuda
test_cuda: $(BUILD)/test_cuda_baseline $(BUILD)/test_cuda_block_per_row $(BUILD)/test_cuda_shared_tiled
	$(BUILD)/test_cuda_baseline
	$(BUILD)/test_cuda_block_per_row
	$(BUILD)/test_cuda_shared_tiled
endif

test: $(BUILD)/test_core $(BUILD)/test_reordered $(BUILD)/mvm
	OMP_NUM_THREADS=2 $(BUILD)/test_core
	mpiexec -n 6 $(BUILD)/test_reordered
	python3 tests/test_mpi.py --binary $(BUILD)/mvm

clean:
	rm -rf $(BUILD)

-include $(DEPS)
