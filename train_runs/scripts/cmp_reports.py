import json, os, sys

RUNS = r"D:\robomaster project\train_runs"
rows = sys.argv[1:] or [
    "bgprobe_v5_sky", "bgprobe_v9_sky",
    "bgprobe_v5_random", "bgprobe_v9_random",
    "det_probe_a", "det_probe_b", "det_probe_c_nocam",
]
hdr = ("report", "sc", "err_mean", "err_med", "err_p95", "prog_m", "min_m", "wall", "tip")
print("%-24s %-3s %9s %8s %8s %7s %7s %5s %4s" % hdr)
for n in rows:
    p = os.path.join(RUNS, n + ".json")
    if not os.path.exists(p):
        print(n, "MISSING")
        continue
    d = json.load(open(p, encoding="utf-8"))
    for sc, s in d["scenes"].items():
        print("%-24s %-3s %9.3f %8.2f %8.2f %7.3f %7.3f %5d %4d" % (
            n, sc, s["err_mean_deg"], s["err_median_deg"], s["err_p95_deg"],
            s["progress_mean_m"], s["progress_min_m"], s["wall_hit_steps"],
            s.get("tip_events", 0)))
