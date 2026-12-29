#!/bin/bash
# bench.sh - runs every CUDA version with several block configurations under
# nsys and collects the average time of each kernel in results/bench.csv
# (columns: version,bx,by,kernel,instances,avg_ns,total_ms).
# For regtiled the two numbers are (T = threads of the 1D block, rows per block).
# Usage: ./bench.sh
# The script is RESUMABLE: configurations already present in results/bench.csv
# are skipped, so after an interruption just run it again. To start from scratch
# delete results/bench.csv. Each run has a 10-minute timeout; the output of a
# failed run is kept in results/fail_<version>_<bx>x<by>.log
cd "$(dirname "$0")"
OUT=${OUT:-results/bench.csv}              # OUT=file ./bench.sh to write elsewhere
[ -f $OUT ] || echo "version,bx,by,kernel,instances,avg_ns,total_ms" > $OUT
CFG=./data/2006/2006_000000000000.cfg
# Temporary files go to the Linux disk: /tmp is a small RAM disk and fills up.
export TMPDIR=$HOME/bench_tmp
mkdir -p $TMPDIR

run() {   # run <version> <bx> <by>
  v=$1; bx=$2; by=$3
  grep -q "^$v,$bx,$by," $OUT && return      # already measured
  make sciara-fv2_$v >/dev/null 2>&1 || { echo "BUILD FAILED $v"; return; }
  rm -rf $TMPDIR/*                           # leftovers of the previous run
  LOG=results/fail_${v}_${bx}x${by}.log
  # Trace only CUDA (no CPU sampling): far smaller temporary files.
  timeout 600 nsys profile -o $TMPDIR/b_$v -f true --stats=false \
      --trace=cuda --sample=none --cpuctxsw=none \
      ./sciara-fv2_$v $CFG $TMPDIR/out_$v 1000 1000 1.0 $bx $by >$LOG 2>&1
  if grep -q "CUDA error" $LOG; then          # kernel could not be launched
    echo "NOT RUNNABLE $v $bx $by: $(grep -m1 'CUDA error' $LOG)"; return
  fi
  nsys stats -q -r cuda_gpu_kern_sum --format csv $TMPDIR/b_$v.nsys-rep 2>/dev/null |
  python3 -c "
import csv,sys
rows=list(csv.reader(l for l in sys.stdin if l[0].isdigit()))
for r in rows:
    name=r[8].split('(')[0]
    print('$v,$bx,$by,%s,%s,%s,%.1f'%(name,r[2],r[3],float(r[1])/1e6))
" >> $OUT
  md5=$(md5sum $TMPDIR/out_${v}*Temperature.asc 2>/dev/null | cut -c1-8)   # correctness check
  if grep -q "^$v,$bx,$by," $OUT; then echo "done $v $bx $by md5=$md5"; rm -f $LOG
  else echo "FAILED $v $bx $by (see $LOG)"; fi
}

if [ $# -eq 3 ]; then run $1 $2 $3; exit; fi   # ./bench.sh version bx by

for c in "8 8" "16 8" "16 16" "32 8" "32 16" "32 32"; do run global $c; done
for c in "8 8" "16 8" "16 16" "32 8" "32 16" "32 32"; do run tiled $c; done
for c in "8 8" "16 8" "16 16" "32 8" "32 16"; do run cfame $c; done
for c in "8 8" "16 8" "16 16" "32 8" "32 16" "32 32"; do run cfamo $c; done
for c in "32 8" "32 16" "32 32" "64 16" "128 16" "256 16"; do run regtiled $c; done
