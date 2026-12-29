# Sciara-fv2 on GPUs

Five CUDA versions of the Sciara-fv2 lava-flow cellular automaton (Mt Etna 2006 test case,
517 x 378 cells, 16,000 steps). Project for the course *Massively Parallel Programming on GPUs*,
University of Calabria. The serial/OpenMP program and the `naive` and `tiled_*` CUDA files are
the course material.

| Version | File | Idea |
|---|---|---|
| Global | `sciara_fv2_global.cu` | one thread per cell, global memory only (baseline) |
| Tiling | `sciara_fv2_tiled.cu` | 2D blocks with halo in shared memory |
| Register Tiling | `sciara_fv2_regtiled.cu` | 1D blocks sweeping the rows; previous and next row in registers |
| CfAMe | `sciara_fv2_cfame.cu` | outflows and mass balance fused, 8 flows per cell in shared memory (gather) |
| CfAMo | `sciara_fv2_cfamo.cu` | fused, 2 accumulators per cell, one direction at a time (scatter) |

## Build and run
```bash
make sciara-fv2_global && make run_global      # also: tiled, regtiled, cfame, cfamo, serial, omp
make run_global GLOBAL_BLOCK="32 16"           # another block size
```
Each `run_*` target ends with the MD5 of the final temperature map. The defaults are the best
blocks measured on the GTX 980.

Options, passed as `EXTRA=...` together with `make -B`:

| Option | Effect |
|---|---|
| `-DNO_MASS_FIX` | mass balance of the provided code (see below) |
| `-DSF_DEVICE_MEMORY` | outflows in GPU memory instead of unified memory (experiment) |
| `-gencode=arch=compute_52,code=compute_52 -ftz=true` | GTX 980 build used for the measurements |

## Mass conservation
The provided `massBalance` does not write the cells left without lava (the `else` branch was removed
by commit `d9787af`). After the pointer swap the old lava comes back and solidifies twice: 93,980 m
against 46,998 m emitted. The serial/OpenMP program and the five versions above restore the branch.
The other CUDA files of the course are unchanged.

| Program | MD5 (default) | MD5 with `-DNO_MASS_FIX` |
|---|---|---|
| serial, OpenMP on JPDM2 | `704a4a65...` (checksum of the assignment) | `fb9510d3...` |
| Global, Tiling, Register Tiling, CfAMe | `cee3de44...` | `0a966233...` (course CUDA program) |
| CfAMo | `6e020ae2...` | `2bf35fd3...` (course CfAMo) |

GPU and CPU maps cannot match bit by bit: the model amplifies round-off. The total mass is the same.

## Measurements
- `lab_gtx980_fix.sh`: GTX 980, all block configurations, elapsed times and Roofline counters (`nvprof`).
  `lab_gtx980.sh` and `lab_gtx980_best.sh` do the same for the provided code.
- `analyze_gtx980.py`: turns a results folder into tables and Roofline points.
- `bench.sh`, `results/`: RTX 4060 Laptop (WSL2, Nsight Systems); see `results/LEGGIMI.txt`.

GTX 980, best blocks, outflows + mass balance per step: Global 231 us, Tiling 259, CfAMe 268,
CfAMo 282, Register Tiling 400. Whole program: Global 6.9 s, OpenMP (8 threads) 54 s, serial 443 s.
