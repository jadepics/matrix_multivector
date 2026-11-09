# Percorso alternativo per chi usa un progetto Makefile in CLion.
# CMake e questo Makefile compilano GLI STESSI sorgenti.
MPICC ?= mpicc
BUILD ?= build-make
CFLAGS ?= -O3 -g -std=c11 -Wall -Wextra -Wpedantic
CPPFLAGS += -Iinclude
CFLAGS += -fopenmp
LDLIBS += -fopenmp -lm
ifeq ($(NATIVE),1)
CFLAGS += -march=native
endif

SOURCES = common partition grid matgen kernel serial mvm options validate benchmark
OBJECTS = $(addprefix $(BUILD)/,$(addsuffix .o,$(SOURCES)))
DEPS = $(OBJECTS:.o=.d) $(BUILD)/main.d $(BUILD)/test_core.d $(BUILD)/test_reordered.d

.PHONY: all clean test
all: $(BUILD)/mvm

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/%.o: src/%.c | $(BUILD)
	$(MPICC) $(CPPFLAGS) $(CFLAGS) -MMD -MP -c $< -o $@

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

test: $(BUILD)/test_core $(BUILD)/test_reordered $(BUILD)/mvm
	OMP_NUM_THREADS=2 $(BUILD)/test_core
	mpiexec -n 6 $(BUILD)/test_reordered
	python3 tests/test_mpi.py --binary $(BUILD)/mvm

clean:
	rm -rf $(BUILD)

-include $(DEPS)
