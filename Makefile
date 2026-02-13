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
OUTPUT_CONFIG=./data/2006/output_2006
OUTPUT=./data/2006/output_2006_000000016000_Temperature.asc #md5sum: 0c071cd864046d3c6aaf30997290ad6c
STEPS=1000
REDUCE_INTERVL=1000
THICKNESS_THRESHOLD=1.0#resulting in 16000 steps


###############################
# VIM'S TERMDEBUG RUN COMMAND #
###############################

# Run ./data/2006/2006_000000000000.cfg ./data/2006_OUT/output_2006 1000 1000 1.0


###############
# COMPILATION #
###############

SERIAL = sciara_serial
OMP = sciara_omp
CUDA = sciara_cuda

default:$(CUDA)

$(SERIAL): *.cpp 
	$(CPPC) $^ -o $@ -O2

$(OMP): *.cpp 
	$(CPPC) $^ -o $@ -fopenmp -O2

$(CUDA): *.cu cal2DBuffer.cpp cal2DBufferIO.cpp configurationPathLib.cpp GISInfo.cpp io.cpp vent.cpp
	nvcc $^ -o $@ -O2 --disable-warnings


#############
# EXECUTION #
#############
.PHONY: run run_serial run_omp run_cuda

run: run_cuda

run_serial:
	./$(SERIAL) $(INPUT_CONFIG) $(OUTPUT_CONFIG) $(STEPS) $(REDUCE_INTERVL) $(THICKNESS_THRESHOLD) && md5sum $(OUTPUT)

THREADS = 8
run_omp:
	OMP_NUM_THREADS=$(THREADS) ./$(OMP) $(INPUT_CONFIG) $(OUTPUT_CONFIG) $(STEPS) $(REDUCE_INTERVL) $(THICKNESS_THRESHOLD) && md5sum $(OUTPUT)

run_cuda:
	./$(CUDA) $(INPUT_CONFIG) $(OUTPUT_CONFIG) $(STEPS) $(REDUCE_INTERVL) $(THICKNESS_THRESHOLD) && md5sum $(OUTPUT)


############
# CLEAN UP #
############

clean:
	rm -f $(SERIAL) $(OMP) $(CUDA) *.o *output*

wipe:
	rm -f *.o *output*
