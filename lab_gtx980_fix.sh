#!/bin/bash
# lab_gtx980_fix.sh - all the measurements of lab_gtx980.sh and lab_gtx980_best.sh again,
# with every program (serial and OpenMP included) with the mass correction (the default). Same protocol.
# Results: results_gtx980_fix/ (every block) and results_gtx980_fix_best/ (best blocks).
#     nohup bash lab_gtx980_fix.sh > /dev/null 2>&1 &
cd "$(dirname "$0")" || exit 1
ALL=results_gtx980_fix; BEST=results_gtx980_fix_best
mkdir -p $ALL/nvprof $BEST/nvprof $BEST/bin
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
exec > $ALL/log.txt 2>&1
CFG=./data/2006/2006_000000000000.cfg
NV='-gencode=arch=compute_52,code=compute_52 -ftz=true'
PROF="nvprof --unified-memory-profiling off --csv"
VERSIONS="global tiled regtiled cfame cfamo"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
md() { md5sum $TMP/$1*Temperature.asc 2>/dev/null | cut -c1-${2:-8}; }
solid() { tail -n +7 $TMP/$1*SolidifiedLavaThickness.asc | awk '{for(i=1;i<=NF;i++)s+=$i} END{printf "%.1f",s}'; }
want() { [ $1 = cfamo ] && echo 6e020ae2 || echo cee3de44; }
check() { [ "$(md o)" = "$(want $1)" ] || echo "WRONG MD5: $1 $2 got '$(md o)'"; }

echo "=== machine"; uptime; date
echo "=== build"
make -B sciara-fv2_serial sciara-fv2_omp >/dev/null || echo "BUILD FAILED serial/omp"
for v in $VERSIONS; do
  make -B sciara-fv2_$v EXTRA="$NV -DSF_DEVICE_MEMORY" >/dev/null 2>&1 && cp sciara-fv2_$v $BEST/bin/dev_$v || echo "BUILD FAILED dev $v"
  make -B sciara-fv2_$v EXTRA="$NV -Xptxas -v" > $ALL/build_$v.txt 2>&1 && cp sciara-fv2_$v $BEST/bin/um_$v || echo "BUILD FAILED um $v"
done

echo "=== serial and OpenMP with MASS_FIX (assignment: 704a4a65d1890589e952b155d53b110d)"
for v in serial omp; do
  s=$(date +%s)
  OMP_NUM_THREADS=8 ./sciara-fv2_$v $CFG $TMP/$v 1000 1000 1.0 >/dev/null
  echo "$v elapsed_s=$(( $(date +%s) - s )) md5=$(md $v 32) solidified_m=$(solid $v)"
done

configs() { case $1 in regtiled) echo "32,8 32,16 32,32 64,16 128,16 256,16";; *) echo "8,8 16,8 16,16 32,8 32,16 32,32";; esac; }
echo "=== timings: every block configuration, 3 runs each"
for n in 1 2 3; do for v in $VERSIONS; do for c in $(configs $v); do
  rm -f $TMP/o*
  $PROF --log-file $ALL/nvprof/time_${v}_${c/,/x}_$n.csv ./$BEST/bin/um_$v $CFG $TMP/o 1000 1000 1.0 ${c/,/ } > $TMP/stdout 2>&1
  echo "$v $c run $n: $(grep ';' $TMP/stdout | tail -1) md5=$(md o)"
done; done; done
uptime

python3 analyze_gtx980.py --dir $ALL > /dev/null || echo "ANALYSIS FAILED"
block() { awk -F, -v v=$1 '$1==v && (m=="" || $6+0<m) {m=$6+0; b=$2" "$3} END{print b}' $ALL/grid.csv; }
exec > $BEST/log.txt 2>&1
for v in $VERSIONS; do echo "best $v $(block $v)"; done
uptime
echo "=== times, one run at a time (elapsed: wall clock of the program, no profiler)"
for n in 1 2 3; do for v in $VERSIONS; do for m in um dev; do
  rm -f $TMP/o*
  s=$(date +%s.%N)
  p=$(./$BEST/bin/${m}_$v $CFG $TMP/o 1000 1000 1.0 $(block $v) | grep ';' | tail -1 | tr -d ' ')
  e=$(date +%s.%N)
  echo "elapsed $m $v $n $(echo "$e - $s" | bc) loop $p md5 $(md o)"; check $v $m
  $PROF --log-file $BEST/nvprof/${m}time_${v}_$n.csv ./$BEST/bin/${m}_$v $CFG $TMP/o 1000 1000 1.0 $(block $v) >/dev/null 2>&1
done; done; done
uptime
echo "=== mass"
for v in $VERSIONS; do rm -f $TMP/o*; ./$BEST/bin/um_$v $CFG $TMP/o 1000 1000 1.0 $(block $v) >/dev/null; echo "$v solidified_m=$(solid o)"; done
echo "=== Roofline"
for v in $VERSIONS; do
  $PROF --print-gpu-trace --log-file $BEST/nvprof/trace_$v.csv ./$BEST/bin/um_$v $CFG $TMP/t 1000 1000 1.0 $(block $v) >/dev/null 2>&1 || echo "trace failed $v"
done
counters() {   # counters <gpu> <kind> <metrics>: they do not depend on the load
  export CUDA_VISIBLE_DEVICES=$1
  for v in $VERSIONS; do
    case $v in cfa*) flow=${v}_outflows_massBalance_kernel;; *) flow="outflows_kernel massBalance_kernel";; esac
    for k in $flow temperatureDrop_kernel boundaryConditions_kernel reduceSum_kernel; do
      i=8000; [ $k = reduceSum_kernel ] && i=8
      $PROF --log-file $BEST/nvprof/$2_${v}_$k.csv --kernels "::$k:$i" --metrics $3 ./$BEST/bin/um_$v $CFG $TMP/$2 1000 1000 1.0 $(block $v) >/dev/null 2>&1 || echo "metrics failed $2 $v $k"
    done
  done
}
counters 1 dram flop_count_dp,dram_read_transactions,dram_write_transactions &
counters 0 shared shared_load_transactions,shared_store_transactions &
wait
date
echo "=== done"
