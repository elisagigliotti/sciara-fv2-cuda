#!/bin/bash
# lab_gtx980.sh - collects on JPDM2 (the GTX 980 workstation of the course, slides
# 6-7) everything the report still needs. Run it from this folder, detached so that
# it survives the end of the ssh connection:
#     nohup bash lab_gtx980.sh > /dev/null 2>&1 &
#     tail -f results_gtx980/log.txt          (Ctrl+C only stops the display)
# Results go to results_gtx980/ : bring that folder back.
# It can be interrupted and started again: timing runs already saved are skipped.
# NOTE: written without access to a GTX 980, so it has NOT been tested there.
#       If a step fails the script goes on; read the messages in log.txt.
cd "$(dirname "$0")" || exit 1
# MASS_FIX=1 nohup bash lab_gtx980.sh ...   measures the mass-conserving variant instead
OUT=results_gtx980; [ "$MASS_FIX" = 1 ] && OUT=results_gtx980_fix; mkdir -p $OUT/nvprof $OUT/out
exec > >(tee -a $OUT/log.txt) 2>&1
CFG=./data/2006/2006_000000000000.cfg
NV='-gencode=arch=compute_52,code=compute_52 -ftz=true'   # from the assignment
OLD=-DNO_MASS_FIX                 # the correction is the default: this gives the provided code
[ "$MASS_FIX" = 1 ] || NV="$NV $OLD"
VERSIONS="global tiled regtiled cfame cfamo"
PROF="nvprof --unified-memory-profiling off --csv"
command -v nvprof >/dev/null || { echo "nvprof not found: ask where CUDA is installed"; exit 1; }
command -v nvcc >/dev/null || { echo "nvcc not found: ask where CUDA is installed"; exit 1; }

# JPDM2 has two GTX 980 and is shared: use the one with less work on it.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
[ -z "$CUDA_VISIBLE_DEVICES" ] && export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits | sort -t, -k2,2n -k3,3n | head -1 | cut -d, -f1)
echo "=== machine (GPU index $CUDA_VISIBLE_DEVICES)"; uptime; date; nvidia-smi --query-gpu=name,driver_version --format=csv; nvcc --version | tail -2; g++ --version | head -1
nvprof --query-metrics > $OUT/available_metrics.txt 2>&1

echo "=== serial and OpenMP reference (assignment checksum on JPDM2: 704a4a65d1890589e952b155d53b110d)"
make -B sciara-fv2_serial sciara-fv2_omp EXTRA=$OLD >/dev/null || echo "BUILD FAILED serial/omp"
for v in serial omp; do
  rm -f $OUT/out/$v*
  s=$(date +%s)
  OMP_NUM_THREADS=8 ./sciara-fv2_$v $CFG $OUT/out/$v 1000 1000 1.0 >/dev/null
  echo "$v elapsed_s=$(( $(date +%s) - s )) md5=$(md5sum $OUT/out/$v*Temperature.asc | cut -d' ' -f1)"
done

echo "=== mass conservation: provided code and correction (emitted lava: 46997.8 m)"
solid() { tail -n +7 $1*SolidifiedLavaThickness.asc | awk '{for(i=1;i<=NF;i++)s+=$i} END{printf "%.1f",s}'; }
echo "serial solidified_m=$(solid $OUT/out/serial)"
if make -B sciara-fv2_serial >/dev/null; then
  ./sciara-fv2_serial $CFG $OUT/out/fixserial 1000 1000 1.0 >/dev/null
  echo "serial MASS_FIX solidified_m=$(solid $OUT/out/fixserial) md5=$(md5sum $OUT/out/fixserial*Temperature.asc | cut -d' ' -f1)"
fi
for v in $VERSIONS; do
  make -B sciara-fv2_$v EXTRA="${NV% $OLD}" >/dev/null 2>&1 || { echo "BUILD FAILED $v MASS_FIX"; continue; }
  c="32 16"; [ $v = regtiled ] && c="128 16"
  ./sciara-fv2_$v $CFG $OUT/out/fix$v 1000 1000 1.0 $c >/dev/null
  echo "$v MASS_FIX solidified_m=$(solid $OUT/out/fix$v) md5=$(md5sum $OUT/out/fix$v*Temperature.asc | cut -c1-8)"
done

echo "=== build the CUDA versions for compute_52 (default: same behaviour as the reference)"
for v in $VERSIONS; do make -B sciara-fv2_$v EXTRA="$NV -Xptxas -v" > $OUT/build_$v.txt 2>&1 || echo "BUILD FAILED $v (see $OUT/build_$v.txt)"; done

configs() {   # block configurations of each version
  case $1 in
    regtiled) echo "32,8 32,16 32,32 64,16 128,16 256,16" ;;
    *)        echo "8,8 16,8 16,16 32,8 32,16 32,32" ;;   # 32x32 may not launch
  esac
}

echo "=== timings: every block configuration, 3 runs each (the long part)"
for n in 1 2 3; do            # one full round first: usable even if you must leave
  for v in $VERSIONS; do
    for c in $(configs $v); do
      f=$OUT/nvprof/time_${v}_${c/,/x}_$n.csv
      grep -q 'temperatureDrop' $f 2>/dev/null && continue
      rm -f $OUT/out/$v*
      $PROF --log-file $f ./sciara-fv2_$v $CFG $OUT/out/$v 1000 1000 1.0 ${c/,/ } > $OUT/nvprof/stdout.txt 2>&1
      echo "$v $c run $n: $(grep ';' $OUT/nvprof/stdout.txt | tail -1) md5=$(md5sum $OUT/out/$v*Temperature.asc 2>/dev/null | cut -c1-8)"
    done
  done
done
echo "reference md5 on another GPU: 0a966233 (cfamo: 2bf35fd3); with MASS_FIX=1: cee3de44 (6e020ae2)"

echo "=== Roofline: counters of one invocation (step 8000) of each kernel, block 32x16"
roof() {   # roof <version> <kernel> <invocation> <bx> <by>
  local v=$1 k=$2 i=$3; shift 3
  for kind in dram shared; do
    if [ $kind = dram ]; then M=flop_count_dp,dram_read_transactions,dram_write_transactions,l2_read_transactions,l2_write_transactions,gld_transactions,gst_transactions
    else M=shared_load_transactions,shared_store_transactions; fi
    $PROF --log-file $OUT/nvprof/${kind}_${v}_$k.csv \
      --kernels "::$k:$i" --metrics $M ./sciara-fv2_$v $CFG $OUT/out/m 1000 1000 1.0 "$@" >/dev/null 2>&1 \
      || echo "metrics failed: $v $k $kind"
  done
  echo "counters: $v $k"
}
for v in $VERSIONS; do
  c="32 16"; [ $v = regtiled ] && c="128 16"
  # duration of every single invocation, to time exactly the one that is counted
  $PROF --print-gpu-trace --log-file $OUT/nvprof/trace_$v.csv \
    ./sciara-fv2_$v $CFG $OUT/out/m 1000 1000 1.0 $c >/dev/null 2>&1 || echo "trace failed: $v"
  case $v in
    cfame) flow=cfame_outflows_massBalance_kernel ;;
    cfamo) flow=cfamo_outflows_massBalance_kernel ;;
    *)     flow="outflows_kernel massBalance_kernel" ;;
  esac
  for k in $flow temperatureDrop_kernel boundaryConditions_kernel emit_lava_kernel; do roof $v $k 8000 $c; done
  roof $v reduceSum_kernel 8 $c
done
echo "=== done. Bring back the folder $OUT"
