#!/bin/bash
# lab_gtx980_best.sh - second session on JPDM2, after lab_gtx980.sh: only the best
# configuration of each version. Elapsed times without profiler, outflows in unified
# or GPU memory (-DSF_DEVICE_MEMORY), Roofline counters. Results: results_gtx980_best/
#     nohup bash lab_gtx980_best.sh > /dev/null 2>&1 &
cd "$(dirname "$0")" || exit 1
OUT=results_gtx980_best; mkdir -p $OUT/nvprof $OUT/bin
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
exec > $OUT/log.txt 2>&1
CFG=./data/2006/2006_000000000000.cfg
NV='-gencode=arch=compute_52,code=compute_52 -ftz=true -DNO_MASS_FIX'   # provided code; corrected one: lab_gtx980_fix.sh
PROF="nvprof --unified-memory-profiling off --csv"
VERSIONS="global tiled regtiled cfame cfamo"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
block() { case $1 in global|cfamo) echo "16 8";; tiled|regtiled) echo "32 8";; cfame) echo "16 16";; esac; }
for v in $VERSIONS; do
  make -B sciara-fv2_$v EXTRA="$NV -DSF_DEVICE_MEMORY" >/dev/null 2>&1 && cp sciara-fv2_$v $OUT/bin/dev_$v || echo "BUILD FAILED dev $v"
  make -B sciara-fv2_$v EXTRA="$NV" >/dev/null 2>&1 && cp sciara-fv2_$v $OUT/bin/um_$v || echo "BUILD FAILED um $v"
done
uptime
echo "=== times, one run at a time (elapsed: wall clock of the program, no profiler)"
for n in 1 2 3; do for v in $VERSIONS; do for m in um dev; do
  s=$(date +%s.%N)
  p=$(./$OUT/bin/${m}_$v $CFG $TMP/o 1000 1000 1.0 $(block $v) | grep ';' | tail -1 | tr -d ' ')
  e=$(date +%s.%N)
  echo "elapsed $m $v $n $(echo "$e - $s" | bc) loop $p md5 $(md5sum $TMP/o*Temperature.asc | cut -c1-8)"
  rm -f $TMP/o*
  $PROF --log-file $OUT/nvprof/${m}time_${v}_$n.csv ./$OUT/bin/${m}_$v $CFG $TMP/o 1000 1000 1.0 $(block $v) >/dev/null 2>&1
done; done; done
uptime
echo "=== Roofline"
for v in $VERSIONS; do
  $PROF --print-gpu-trace --log-file $OUT/nvprof/trace_$v.csv ./$OUT/bin/um_$v $CFG $TMP/t 1000 1000 1.0 $(block $v) >/dev/null 2>&1 || echo "trace failed $v"
done
counters() {   # counters <gpu> <kind> <metrics>: they do not depend on the load
  export CUDA_VISIBLE_DEVICES=$1
  for v in $VERSIONS; do
    case $v in cfa*) flow=${v}_outflows_massBalance_kernel;; *) flow="outflows_kernel massBalance_kernel";; esac
    for k in $flow temperatureDrop_kernel boundaryConditions_kernel reduceSum_kernel; do
      i=8000; [ $k = reduceSum_kernel ] && i=8
      $PROF --log-file $OUT/nvprof/$2_${v}_$k.csv --kernels "::$k:$i" --metrics $3 ./$OUT/bin/um_$v $CFG $TMP/$2 1000 1000 1.0 $(block $v) >/dev/null 2>&1 || echo "metrics failed $2 $v $k"
    done
  done
}
counters 1 dram flop_count_dp,dram_read_transactions,dram_write_transactions &
counters 0 shared shared_load_transactions,shared_store_transactions &
wait
echo "=== done"
