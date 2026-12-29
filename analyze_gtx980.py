#!/usr/bin/env python3
"""Turns the folder produced by lab_gtx980.sh into the tables of the report and
the Roofline plot.

    python analyze_gtx980.py [--dir results_gtx980]
           [--peak GFLOPS --dram GB_per_s --shared GB_per_s]

The default ceilings are those of the course slides for JPDM2 (page 6 and 71):
155.6 GFLOP/s in double precision, 224.4 GB/s for the global memory and
2119.7 GB/s for the shared memory (measured with gpumembench by the teacher).
Outputs (inside the folder): grid.csv, roofline.csv, summary.txt, roofline.tex
"""
import argparse, collections, csv, pathlib, statistics, sys

TRANSACTION_BYTES = 32            # size of a DRAM / shared memory transaction
STEP = 8000                       # invocation measured by lab_gtx980.sh
UNIT = {"s": 1e6, "ms": 1e3, "us": 1.0, "ns": 1e-3}      # to microseconds
VERSIONS = ["global", "tiled", "regtiled", "cfame", "cfamo"]


def short(name):
    return name.split("(")[0].strip()


def nvprof_table(path, first_columns):
    """Returns (header, rows) of the first table whose header starts with one of
    first_columns. nvprof writes '==pid==' comment lines around the CSV."""
    lines = [l for l in path.read_text(errors="replace").splitlines()
             if l.strip() and not l.startswith("==")]
    for i, l in enumerate(lines):
        if l.startswith(tuple('"%s"' % c for c in first_columns)):
            rows = list(csv.reader(lines[i:]))
            return rows[0], rows[1:]
    return None, []


def summary_times(path):
    """{kernel: (average time in us, calls)} of one timing run."""
    head, rows = nvprof_table(path, ["Type", "Time(%)"])
    if not head:
        return {}
    units, out = rows[0], {}
    i_avg, i_calls, i_name = (head.index(c) for c in ("Avg", "Calls", "Name"))
    for r in rows[1:]:
        if len(r) != len(head) or "_kernel" not in r[i_name]:
            continue
        out[short(r[i_name])] = (float(r[i_avg]) * UNIT[units[i_avg]], int(r[i_calls]))
    return out


def trace_durations(path):
    """{kernel: [duration in us of every invocation, in order]}."""
    head, rows = nvprof_table(path, ["Start"])
    out = collections.defaultdict(list)
    if not head:
        return out
    units = rows[0]
    i_dur, i_name = head.index("Duration"), head.index("Name")
    for r in rows[1:]:
        if len(r) == len(head) and "_kernel" in r[i_name]:
            out[short(r[i_name])].append(float(r[i_dur]) * UNIT[units[i_dur]])
    return out


def metrics(path):
    head, rows = nvprof_table(path, ["Device"])
    if not head or "Metric Name" not in head:
        return {}
    i_name, i_avg = head.index("Metric Name"), head.index("Avg")
    return {r[i_name]: float(r[i_avg]) for r in rows if len(r) == len(head)}


def grid(folder, report):
    runs = collections.defaultdict(list)            # (version, bx, by) -> runs
    for path in sorted((folder / "nvprof").glob("time_*.csv")):
        _, version, block, _n = path.stem.split("_")
        times = summary_times(path)
        if times.get("temperatureDrop_kernel", (0, 0))[1] != 16000:
            report.append("incomplete run ignored: " + path.name)
            continue
        bx, by = map(int, block.split("x"))
        runs[(version, bx, by)].append(times)
    rows = []
    for (v, bx, by), reps in runs.items():
        def med(*names):
            if not any(n in reps[0] for n in names):
                return None
            return statistics.median(sum(t[n][0] for n in names if n in t) for t in reps)
        rows.append(dict(version=v, bx=bx, by=by,
            outflows_us=med("outflows_kernel"), massbalance_us=med("massBalance_kernel"),
            flow_total_us=med("outflows_kernel", "massBalance_kernel",
                              "cfame_outflows_massBalance_kernel", "cfamo_outflows_massBalance_kernel"),
            tempdrop_us=med("temperatureDrop_kernel"), boundary_us=med("boundaryConditions_kernel"),
            kernels_total_s=statistics.median(sum(a * c for a, c in t.values()) / 1e6 for t in reps),
            runs=len(reps)))
    rows.sort(key=lambda r: (VERSIONS.index(r["version"]), r["bx"], r["by"]))
    if not rows:
        return rows
    ref = [r["flow_total_us"] for r in rows if r["version"] == "global"]
    for r in rows:
        r["speedup_flow_vs_global"] = min(ref) / r["flow_total_us"] if ref else None
    with open(folder / "grid.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows({k: ("" if x is None else round(x, 3) if isinstance(x, float) else x)
                     for k, x in r.items()} for r in rows)
    report.append("\nBest configuration of each version (median of the runs)")
    for v in VERSIONS:
        mine = [r for r in rows if r["version"] == v]
        if mine:
            b = min(mine, key=lambda r: r["flow_total_us"])
            report.append("  %-9s %3dx%-3d flow %8.1f us  speed-up %.2f  all kernels %.1f s" % (
                v, b["bx"], b["by"], b["flow_total_us"], b["speedup_flow_vs_global"], b["kernels_total_s"]))
    return rows


def roofline_points(folder, report):
    points = []
    for path in sorted((folder / "nvprof").glob("dram_*.csv")):
        _, version, kernel = path.stem.split("_", 2)
        m = metrics(path)
        s = metrics(path.with_name(path.name.replace("dram_", "shared_", 1)))
        trace = trace_durations(folder / "nvprof" / ("trace_%s.csv" % version))
        calls = trace.get(kernel, [])
        index = 7 if kernel == "reduceSum_kernel" else STEP - 1
        if "flop_count_dp" not in m or index >= len(calls):
            report.append("no data for %s / %s" % (version, kernel))
            continue
        flops, us = m["flop_count_dp"], calls[index]
        dram = TRANSACTION_BYTES * (m.get("dram_read_transactions", 0) + m.get("dram_write_transactions", 0))
        shared = TRANSACTION_BYTES * (s.get("shared_load_transactions", 0) + s.get("shared_store_transactions", 0))
        points.append(dict(version=version, kernel=kernel, flops=flops, time_us=us,
            gflops=flops / us / 1e3, dram_bytes=dram, shared_bytes=shared,
            ai_dram=flops / dram if dram else None, ai_shared=flops / shared if shared else None))
    if points:
        with open(folder / "roofline.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=points[0].keys())
            w.writeheader()
            w.writerows(points)
    return points


def classify(points, a, report):
    report.append("\nRoofline points (step %d)" % STEP)
    for p in points:
        line = "  %-9s %-36s %8.2f GFLOP/s  AI(DRAM) %s" % (
            p["version"], p["kernel"], p["gflops"],
            "-" if p["ai_dram"] is None else "%.3f" % p["ai_dram"])
        if a.peak and a.dram and p["ai_dram"]:
            kind = "memory bound" if p["ai_dram"] < a.peak / a.dram else "compute bound"
            roof = min(a.peak, a.dram * p["ai_dram"])
            line += "  -> %s, %.0f%% of its roof" % (kind, 100 * p["gflops"] / roof)
        report.append(line)


def plot(folder, points, a):
    names = {"global": "Global", "tiled": "Tiling", "regtiled": "Reg. Tiling", "cfame": "CfAMe", "cfamo": "CfAMo"}
    marks = {"global": "*", "tiled": "square*", "regtiled": "triangle*", "cfame": "diamond*", "cfamo": "pentagon*"}
    colours = {"global": "blue", "tiled": "red", "regtiled": "brown", "cfame": "teal", "cfamo": "violet"}
    good = [p for p in points if p["ai_dram"] and p["gflops"] > 0]
    xs = [p["ai_dram"] for p in good] + [a.peak / a.dram] + ([a.peak / a.shared] if a.shared else [])
    lo, hi = min(xs) / 3, max(xs) * 5
    ys = [p["gflops"] for p in good] + [a.peak]
    out = [r"\begin{tikzpicture}\begin{loglogaxis}[width=0.9\linewidth, height=5cm,",
           r"  xlabel={arithmetic intensity (FLOP/byte)}, ylabel={GFLOP/s},",
           "  xmin=%g, xmax=%g, ymin=%g, ymax=%g," % (lo, hi, min(ys) / 3, a.peak * 2),
           r"  legend style={font=\scriptsize, at={(1.02,1)}, anchor=north west}]"]
    for label, bw, style in (("DRAM", a.dram, "black, thick"), ("shared", a.shared, "gray, dashed")):
        if bw:
            knee = a.peak / bw
            out.append(r"\addplot[%s] coordinates {(%g,%g) (%g,%g) (%g,%g)};" % (
                style, lo, bw * lo, max(knee, lo), a.peak, hi, a.peak))
            out.append(r"\addlegendentry{%s roof}" % label)
    for v in VERSIONS:
        mine = [p for p in good if p["version"] == v]
        if mine:
            out.append(r"\addplot[only marks, mark=%s, %s] coordinates {%s};" % (
                marks[v], colours[v], " ".join("(%g,%g)" % (p["ai_dram"], p["gflops"]) for p in mine)))
            out.append(r"\addlegendentry{%s}" % names[v])
    out.append(r"\end{loglogaxis}\end{tikzpicture}")
    (folder / "roofline.tex").write_text("\n".join(out) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default="results_gtx980")
    ap.add_argument("--peak", type=float, default=155.6, help="peak double precision GFLOP/s")
    ap.add_argument("--dram", type=float, default=224.4, help="global memory bandwidth GB/s")
    ap.add_argument("--shared", type=float, default=2119.7, help="shared memory bandwidth GB/s")
    a = ap.parse_args()
    folder = pathlib.Path(a.dir)
    if not (folder / "nvprof").is_dir():
        sys.exit("folder %s/nvprof not found: run lab_gtx980.sh first" % folder)
    report = []
    log = folder / "log.txt"
    if log.exists():
        report += [l for l in log.read_text(errors="replace").splitlines()
                   if l.startswith(("serial ", "omp ", "BUILD FAILED", "metrics failed"))]
    grid(folder, report)
    points = roofline_points(folder, report)
    classify(points, a, report)
    if a.peak and a.dram and any(p["ai_dram"] for p in points):
        plot(folder, points, a)
        report.append("\nroofline.tex written")
    else:
        report.append("\nno plot: give --peak and --dram (measured with gpumembench or ERT)")
    text = "\n".join(report)
    (folder / "summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
