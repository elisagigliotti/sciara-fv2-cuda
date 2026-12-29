############
# COMPILER #
############
ifndef CPPC
	CPPC=g++
endif


###########
# DATASET #
###########
INPUT_CONFIG=./data/2006/2006_000000000000.cfg
OUTPUT_CONFIG_SERIAL=./data/2006/output_serial_2006
OUTPUT_CONFIG_OMP=./data/2006/output_omp_2006
OUTPUT_CONFIG_NAIVE=./data/2006/output_naive_2006
OUTPUT_CONFIG_TILED_BASIC_HALO=./data/2006/output_tiled_basic_halo_2006
OUTPUT_CONFIG_TILED_BASIC_NO_HALO=./data/2006/output_tiled_basic_no_halo_2006
OUTPUT_CONFIG_TILED_CFAME=./data/2006/output_tiled_cfame_2006
OUTPUT_CONFIG_TILED_CFAMO=./data/2006/output_tiled_cfamo_2006

OUTPUT_SERIAL=$(OUTPUT_CONFIG_SERIAL)_000000016000_Temperature.asc
OUTPUT_OMP=$(OUTPUT_CONFIG_OMP)_000000016000_Temperature.asc
OUTPUT_NAIVE=$(OUTPUT_CONFIG_NAIVE)_000000016000_Temperature.asc
OUTPUT_TILED_BASIC_HALO=$(OUTPUT_CONFIG_TILED_BASIC_HALO)_000000016000_Temperature.asc
OUTPUT_TILED_BASIC_NO_HALO=$(OUTPUT_CONFIG_TILED_BASIC_NO_HALO)_000000016000_Temperature.asc
OUTPUT_TILED_CFAME=$(OUTPUT_CONFIG_TILED_CFAME)_000000016000_Temperature.asc
OUTPUT_TILED_CFAMO=$(OUTPUT_CONFIG_TILED_CFAMO)_000000016000_Temperature.asc
STEPS=1000
REDUCE_INTERVL=1000
THICKNESS_THRESHOLD=1.0 #resulting in 16000 steps


###############
# COMPILATION #
###############
EXEC_NAIVE = sciddicaT_naive


EXEC_SERIAL = sciara-fv2_serial
EXEC_OMP = sciara-fv2_omp
EXEC_NAIVE = sciara-fv2_naive
EXEC_GLOBAL = sciara-fv2_global
EXEC_TILED = sciara-fv2_tiled
EXEC_REGTILED = sciara-fv2_regtiled
EXEC_CFAME = sciara-fv2_cfame
EXEC_CFAMO = sciara-fv2_cfamo
OUTPUT_CONFIG_CFAMO=./data/2006/output_cfamo_2006
OUTPUT_CFAMO=$(OUTPUT_CONFIG_CFAMO)_000000016000_Temperature.asc
OUTPUT_CONFIG_CFAME=./data/2006/output_cfame_2006
OUTPUT_CFAME=$(OUTPUT_CONFIG_CFAME)_000000016000_Temperature.asc
OUTPUT_CONFIG_REGTILED=./data/2006/output_regtiled_2006
OUTPUT_REGTILED=$(OUTPUT_CONFIG_REGTILED)_000000016000_Temperature.asc
# Register tiling: the two block parameters are T (threads of the 1D block) and the rows swept by each block
REGTILED_T = 32
REGTILED_ROWS = 8
OUTPUT_CONFIG_TILED=./data/2006/output_tiled_2006
OUTPUT_TILED=$(OUTPUT_CONFIG_TILED)_000000016000_Temperature.asc
OUTPUT_CONFIG_GLOBAL=./data/2006/output_global_2006
OUTPUT_GLOBAL=$(OUTPUT_CONFIG_GLOBAL)_000000016000_Temperature.asc
EXEC_TILED_BASIC_HALO = sciara-fv2_tiled_basic_halo
EXEC_TILED_BASIC_NO_HALO = sciara-fv2_tiled_basic_no_halo
EXEC_TILED_CFAME = sciara-fv2_tiled_cfame
EXEC_TILED_CFAMO = sciara-fv2_tiled_cfamo

EXECUTABLES = $(EXEC_GLOBAL) $(EXEC_TILED) $(EXEC_REGTILED) $(EXEC_CFAME) $(EXEC_CFAMO) $(EXEC_NAIVE) $(EXEC_TILED_BASIC_HALO) $(EXEC_TILED_BASIC_NO_HALO) $(EXEC_TILED_CFAME) $(EXEC_TILED_CFAMO) #$(EXEC_OMP) $(EXEC_SERIAL)

default: all
all: $(EXECUTABLES)

$(EXEC_SERIAL): *.cpp 
	$(CPPC) $^ -o $@ -O2 -w $(EXTRA)

$(EXEC_OMP): *.cpp 
	$(CPPC) $^ -o $@ -fopenmp -O2 -w $(EXTRA)

$(EXEC_CFAMO): sciara_fv2_cfamo.cu Sciara.cu cal2DBuffer.cpp cal2DBufferIO.cpp configurationPathLib.cpp GISInfo.cpp io.cpp vent.cpp
	nvcc $^ -o $@ -O2 -w $(EXTRA)

$(EXEC_CFAME): sciara_fv2_cfame.cu Sciara.cu cal2DBuffer.cpp cal2DBufferIO.cpp configurationPathLib.cpp GISInfo.cpp io.cpp vent.cpp
	nvcc $^ -o $@ -O2 -w $(EXTRA)

$(EXEC_REGTILED): sciara_fv2_regtiled.cu Sciara.cu cal2DBuffer.cpp cal2DBufferIO.cpp configurationPathLib.cpp GISInfo.cpp io.cpp vent.cpp
	nvcc $^ -o $@ -O2 -w $(EXTRA)

$(EXEC_TILED): sciara_fv2_tiled.cu Sciara.cu cal2DBuffer.cpp cal2DBufferIO.cpp configurationPathLib.cpp GISInfo.cpp io.cpp vent.cpp
	nvcc $^ -o $@ -O2 -w $(EXTRA)

$(EXEC_GLOBAL): sciara_fv2_global.cu Sciara.cu cal2DBuffer.cpp cal2DBufferIO.cpp configurationPathLib.cpp GISInfo.cpp io.cpp vent.cpp
	nvcc $^ -o $@ -O2 -w $(EXTRA)

$(EXEC_NAIVE): sciara_fv2_naive.cu Sciara.cu cal2DBuffer.cpp cal2DBufferIO.cpp configurationPathLib.cpp GISInfo.cpp io.cpp vent.cpp
	nvcc $^ -o $@ -O2 -w $(EXTRA)

$(EXEC_TILED_BASIC_HALO): sciara_fv2_tiled_basic_halo.cu Sciara.cu cal2DBuffer.cpp cal2DBufferIO.cpp configurationPathLib.cpp GISInfo.cpp io.cpp vent.cpp
	nvcc $^ -o $@ -O2 -w $(EXTRA)

$(EXEC_TILED_BASIC_NO_HALO): sciara_fv2_tiled_basic_no_halo.cu Sciara.cu cal2DBuffer.cpp cal2DBufferIO.cpp configurationPathLib.cpp GISInfo.cpp io.cpp vent.cpp
	nvcc $^ -o $@ -O2 -w $(EXTRA)

$(EXEC_TILED_CFAME): sciara_fv2_tiled_cfame.cu Sciara.cu cal2DBuffer.cpp cal2DBufferIO.cpp configurationPathLib.cpp GISInfo.cpp io.cpp vent.cpp
	nvcc $^ -o $@ -O2 -w $(EXTRA)

$(EXEC_TILED_CFAMO): sciara_fv2_tiled_cfamo.cu Sciara.cu cal2DBuffer.cpp cal2DBufferIO.cpp configurationPathLib.cpp GISInfo.cpp io.cpp vent.cpp
	nvcc $^ -o $@ -O2 -w $(EXTRA)

#############
# EXECUTION #
#############
BLOCK_SIZE_0 = 16
BLOCK_SIZE_1 = 16
# Best blocks on the GTX 980 (report, Table 3). Other values: make run_global GLOBAL_BLOCK="32 16"
GLOBAL_BLOCK = 16 8
TILED_BLOCK = 32 8
CFAME_BLOCK = 16 16
CFAMO_BLOCK = 16 8
.PHONY: run run_serial run_omp run_naive run_tiled_basic_halo run_global run_tiled run_regtiled run_cfame run_cfamo

run: run_naive

run_serial: $(EXEC_SERIAL)
	./$(EXEC_SERIAL) $(INPUT_CONFIG) $(OUTPUT_CONFIG_SERIAL) $(STEPS) $(REDUCE_INTERVL) $(THICKNESS_THRESHOLD) && md5sum $(OUTPUT_SERIAL)

THREADS = 8
run_omp: $(EXEC_OMP)
	OMP_NUM_THREADS=$(THREADS) ./$(EXEC_OMP) $(INPUT_CONFIG) $(OUTPUT_CONFIG_OMP) $(STEPS) $(REDUCE_INTERVL) $(THICKNESS_THRESHOLD) && md5sum $(OUTPUT_OMP)

run_cfamo: $(EXEC_CFAMO)
	./$(EXEC_CFAMO) $(INPUT_CONFIG) $(OUTPUT_CONFIG_CFAMO) $(STEPS) $(REDUCE_INTERVL) $(THICKNESS_THRESHOLD) $(CFAMO_BLOCK) && md5sum $(OUTPUT_CFAMO)

run_cfame: $(EXEC_CFAME)
	./$(EXEC_CFAME) $(INPUT_CONFIG) $(OUTPUT_CONFIG_CFAME) $(STEPS) $(REDUCE_INTERVL) $(THICKNESS_THRESHOLD) $(CFAME_BLOCK) && md5sum $(OUTPUT_CFAME)

run_regtiled: $(EXEC_REGTILED)
	./$(EXEC_REGTILED) $(INPUT_CONFIG) $(OUTPUT_CONFIG_REGTILED) $(STEPS) $(REDUCE_INTERVL) $(THICKNESS_THRESHOLD) $(REGTILED_T) $(REGTILED_ROWS) && md5sum $(OUTPUT_REGTILED)

run_tiled: $(EXEC_TILED)
	./$(EXEC_TILED) $(INPUT_CONFIG) $(OUTPUT_CONFIG_TILED) $(STEPS) $(REDUCE_INTERVL) $(THICKNESS_THRESHOLD) $(TILED_BLOCK) && md5sum $(OUTPUT_TILED)

run_global: $(EXEC_GLOBAL)
	./$(EXEC_GLOBAL) $(INPUT_CONFIG) $(OUTPUT_CONFIG_GLOBAL) $(STEPS) $(REDUCE_INTERVL) $(THICKNESS_THRESHOLD) $(GLOBAL_BLOCK) && md5sum $(OUTPUT_GLOBAL)

run_naive: $(EXEC_NAIVE)
	./$(EXEC_NAIVE) $(INPUT_CONFIG) $(OUTPUT_CONFIG_NAIVE) $(STEPS) $(REDUCE_INTERVL) $(THICKNESS_THRESHOLD) $(BLOCK_SIZE_0) $(BLOCK_SIZE_1) && md5sum $(OUTPUT_NAIVE)

run_tiled_basic_halo: $(EXEC_TILED_BASIC_HALO)
	./$(EXEC_TILED_BASIC_HALO) $(INPUT_CONFIG) $(OUTPUT_CONFIG_TILED_BASIC_HALO) $(STEPS) $(REDUCE_INTERVL) $(THICKNESS_THRESHOLD) $(BLOCK_SIZE_0) $(BLOCK_SIZE_1) && md5sum $(OUTPUT_TILED_BASIC_HALO)

run_tiled_basic_no_halo: $(EXEC_TILED_BASIC_NO_HALO)
	./$(EXEC_TILED_BASIC_NO_HALO) $(INPUT_CONFIG) $(OUTPUT_CONFIG_TILED_BASIC_NO_HALO) $(STEPS) $(REDUCE_INTERVL) $(THICKNESS_THRESHOLD) $(BLOCK_SIZE_0) $(BLOCK_SIZE_1) && md5sum $(OUTPUT_TILED_BASIC_NO_HALO)

run_tiled_cfame: $(EXEC_TILED_CFAME)
	./$(EXEC_TILED_CFAME) $(INPUT_CONFIG) $(OUTPUT_CONFIG_TILED_CFAME) $(STEPS) $(REDUCE_INTERVL) $(THICKNESS_THRESHOLD) $(BLOCK_SIZE_0) $(BLOCK_SIZE_1) && md5sum $(OUTPUT_TILED_CFAME)

run_tiled_cfamo: $(EXEC_TILED_CFAMO)
	./$(EXEC_TILED_CFAMO) $(INPUT_CONFIG) $(OUTPUT_CONFIG_TILED_CFAMO) $(STEPS) $(REDUCE_INTERVL) $(THICKNESS_THRESHOLD) $(BLOCK_SIZE_0) $(BLOCK_SIZE_1) && md5sum $(OUTPUT_TILED_CFAMO)

############
# CLEAN UP #
############
clean:
	rm -f $(EXECUTABLES) *.o *output* ./data/2006/output_tiled_cfame_2006* ./data/2006/output_tiled_cfamo_2006*

wipe:
	rm -f *.o *output*

md5sum:
	md5sum ./data/2006/output_naive_2006_000000001000_Temperature.asc ./data/2006/output_tiled_cfamo_2006_000000001000_Temperature.asc ./data/2006/output_naive_2006_000000001000_SolidifiedLavaThickness.asc ./data/2006/output_tiled_cfamo_2006_000000001000_SolidifiedLavaThickness.asc
