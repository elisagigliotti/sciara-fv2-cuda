"""Reads bench.csv and writes summary.csv: for every version and block
configuration, the average time per call of each kernel (microseconds), the
total kernel time (seconds) and the speedup wrt the best Global configuration."""
import csv, collections, pathlib

here = pathlib.Path(__file__).parent
data = collections.defaultdict(dict)
for r in csv.DictReader(open(here / "bench.csv")):
    data[(r["version"], int(r["bx"]), int(r["by"]))][r["kernel"]] = r

# Configurations measured more than once (repeat_*.csv): use the median of the runs.
import statistics
repeats = collections.defaultdict(list)
for f in sorted(here.glob("repeat_*.csv")):
    for r in csv.DictReader(open(f)):
        repeats[(r["version"], int(r["bx"]), int(r["by"]), r["kernel"])].append(r)
for (v, bx, by, kernel), extra in repeats.items():
    runs = [data[(v, bx, by)][kernel]] + extra
    data[(v, bx, by)][kernel] = dict(runs[0],
        avg_ns=statistics.median(float(x["avg_ns"]) for x in runs),
        total_ms=statistics.median(float(x["total_ms"]) for x in runs))

def us(k, *names):
    # sum of the average times (us) of the kernels whose name is in names
    v = [float(k[n]["avg_ns"]) / 1000 for n in names if n in k]
    return sum(v) if v else None

rows = []
for (v, bx, by), k in data.items():
    steps = int(k["temperatureDrop_kernel"]["instances"])
    assert steps == 16000, (v, bx, by, steps)
    flow = us(k, "outflows_kernel", "massBalance_kernel",
              "cfame_outflows_massBalance_kernel", "cfamo_outflows_massBalance_kernel")
    rows.append(dict(version=v, bx=bx, by=by,
        outflows_us=us(k, "outflows_kernel"), massbalance_us=us(k, "massBalance_kernel"),
        flow_total_us=flow,
        tempdrop_us=us(k, "temperatureDrop_kernel"), boundary_us=us(k, "boundaryConditions_kernel"),
        kernels_total_s=sum(float(x["total_ms"]) for x in k.values()) / 1000))

best_global = min(r["flow_total_us"] for r in rows if r["version"] == "global")
for r in rows:
    r["speedup_flow_vs_global"] = best_global / r["flow_total_us"]

order = ["global", "tiled", "regtiled", "cfame", "cfamo"]
rows.sort(key=lambda r: (order.index(r["version"]), r["bx"], r["by"]))
with open(here / "summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    for r in rows:
        w.writerow({k: (round(x, 3) if isinstance(x, float) else x) for k, x in r.items()})

fmt = lambda x: "-" if x is None else f"{x:.0f}"
print("version bx by | outflows massbal flows_tot | tdrop bound | kern_s | speedup")
for r in rows:
    print(f"{r['version']:8} {r['bx']:3} {r['by']:2} | {fmt(r['outflows_us']):>5} {fmt(r['massbalance_us']):>5} {fmt(r['flow_total_us']):>5}"
          f" | {fmt(r['tempdrop_us']):>4} {fmt(r['boundary_us']):>4} | {r['kernels_total_s']:5.1f} | {r['speedup_flow_vs_global']:.2f}")
