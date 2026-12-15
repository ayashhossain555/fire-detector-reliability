"""How far FIgLib's camera-disjoint folds share fires, and whether it matters.

Several cameras often record one fire. FIgLib has no fire identifier, so the sequence DATE is the
proxy: two sequences of one fire share it, and so do some unrelated fires, so dropping every
same-date sequence from calibration removes more than is needed. Each held-out sequence gets its
own threshold, from calibration-camera sequences of other dates. CPU only, no inference.
Writes figlib_fire_overlap.json."""
import json
from pathlib import Path
import numpy as np
import figlib_temporal_conformal as T
H = Path(__file__).resolve().parent
seqs = T.load_sequences(); n = len(seqs); ix = range(n)
folds = [set(f["cameras"]) for f in json.loads(T.TTD_JSON.read_text(encoding="utf-8"))["folds"]]
fo = [next(i for i, c in enumerate(folds) if s["camera"] in c) for s in seqs]
date = [s["name"][:8] for s in seqs]; site = [s["camera"].rsplit("-", 1)[0] for s in seqs]
out = {"n_sequences": n, "n_views": len({s["camera"] for s in seqs}), "n_sites": len(set(site)), "n_dates": len(set(date)),
       "n_sequences_sharing_date_with_another": sum(date.count(d) > 1 for d in date),
       "n_heldout_sequences_with_same_date_in_calibration": sum(any(fo[j] != fo[i] and date[j] == date[i] for j in ix) for i in ix),
       "n_heldout_sequences_with_same_site_in_calibration": sum(any(fo[j] != fo[i] and site[j] == site[i] for j in ix) for i in ix), "runs": {}}
for run in T.RUNS:
    F = T.build(run, seqs)[1]["perframe"]; R = out["runs"][run] = {}
    ca = {(f, d): [j for j in ix if fo[j] != f and date[j] != d] for f, d in set(zip(fo, date))}
    ca0 = {f: [j for j in ix if fo[j] != f] for f in range(4)}
    def both(fit, keep):
        tb = {k: fit(v) for k, v in ca.items()}; t0 = {k: fit(v) for k, v in ca0.items()}
        a = T.summarise(F, list(ix), [t0[fo[i]] for i in ix]); b = T.summarise(F, list(ix), [tb[fo[i], date[i]] for i in ix])
        return {"camera_disjoint_pooled": {k: a[k] for k in keep}, "camera_and_date_disjoint_pooled": {k: b[k] for k in keep}}
    for far in T.FARS:
        R[f"far={far}"] = both(lambda v: T.far_tau(F, v, far), ("false_alarm_rate", "missed_frac", "ttd_min_median"))
    for a in T.ALPHAS:
        for D in T.DELTAS:
            r = both(lambda v: T.conformal_tau(F, v, D, a), ("false_alarm_rate", f"miss_within_{D}f"))
            m = r["camera_and_date_disjoint_pooled"][f"miss_within_{D}f"]; r["date_disjoint_cp95"] = T.cp_ci(round(m * n), n); R[f"alpha={a},delta={D}"] = r
g = lambda k, pre: [abs(r["camera_and_date_disjoint_pooled"][k] - r["camera_disjoint_pooled"][k]) for R in out["runs"].values() for c, r in R.items() if c.startswith(pre)]
out["max_abs_change"] = {k: max(g(k, "far=")) for k in ("false_alarm_rate", "missed_frac", "ttd_min_median")}
cf = [(float(c.split("=")[1].split(",")[0]), r) for R in out["runs"].values() for c, r in R.items() if c.startswith("alpha")]
out["conformal"] = {"n": len(cf), "n_significantly_above_nominal": sum(r["date_disjoint_cp95"][0] > a for a, r in cf),
    "max_excess_over_nominal": max(next(v for k, v in r["camera_and_date_disjoint_pooled"].items() if k.startswith("miss")) - a for a, r in cf)}
# temporal rules: is a longer memory always worse on missed fires at matched per-frame FAR?
tc = json.loads(T.OUT_JSON.read_text(encoding="utf-8"))["runs"]; mono = tot = 0
for R in tc.values():
    for far in ("0.01", "0.05", "0.1"):
        v = [R["matched_far"][f"ema_h{h}"][far]["pooled_heldout"]["missed_frac"] for h in T.HALF_LIVES]; tot += 1; mono += all(x <= y for x, y in zip(v, v[1:]))
out["ema_missed_monotone_in_half_life"] = [mono, tot]
(H / "figlib_fire_overlap.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in out.items() if k != "runs"}, indent=1))
