"""Slot composition of the frozen P1T matched pools (label-side, no model output).

Reads only frozen public-data manifests. Reports, over the 12 fold-replicate pools:
  * A-slot frames absent from E1000 slots, and their embargo distance to same-W,
    same-date evaluation frames;
  * abnormal-frame share and abnormal target pixels per frame in A / E1000 / X slots.
Run from /ssd1/choi/nia_develop with conda env `nia`:
  python "IEEE Access/analysis/slot_composition.py"
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

M = Path("upstream/manifests")
slots = pd.read_csv(M / "v2_c3_exposure_slots.csv.gz")
fs = pd.read_csv(M / "v2_c2_frame_support.csv.gz",
                 usecols=["pair_key", "work_id", "allocation", "rgb_primary_eligible",
                          "capture_date", "epoch_ms", "rgb_target_class2_pixels",
                          "rgb_target_class2_present"]).set_index("pair_key")
folds = pd.read_csv(M / "v2_p2_folds.csv")
fold_of = dict(zip(folds.work_id, folds.p2_fold))

# evaluation frames: eligible Validation RGB frames of confirmatory W
ev = fs[(fs.allocation == "validation") & fs.rgb_primary_eligible & fs.work_id.isin(fold_of)]
ev_times = {k: np.sort(g.epoch_ms.values) for k, g in ev.groupby(["work_id", "capture_date"])}

def delta_ms(key):
    r = fs.loc[key]
    t = ev_times.get((r.work_id, r.capture_date))
    if t is None:
        return np.inf
    i = np.searchsorted(t, r.epoch_ms)
    cand = [abs(t[j] - r.epoch_ms) for j in (i - 1, i) if 0 <= j < len(t)]
    return min(cand)

out = {"pools": []}
tot_a = tot_missing = tot_missing_le1s = 0
comp = {c: {"frames": 0, "abn_frames": 0, "abn_px": 0.0} for c in ["adjacent", "embargo_1000ms", "w_excluded"]}
for (f, r), g in slots.groupby(["outer_fold", "replicate"]):
    a = set(g.loc[g.condition == "adjacent", "pair_key"])
    e = set(g.loc[g.condition == "embargo_1000ms", "pair_key"])
    missing = a - e
    d = np.array([delta_ms(k) for k in missing])
    tot_a += len(a); tot_missing += len(missing); tot_missing_le1s += int((d <= 1000).sum())
    out["pools"].append({"fold": int(f), "replicate": int(r), "A_slots": len(a),
                         "A_not_in_E1000": len(missing), "share": len(missing) / len(a),
                         "max_delta_ms_of_missing": float(d.max()) if len(d) else None})
    for c in comp:
        keys = g.loc[g.condition == c, "pair_key"]
        sub = fs.loc[keys]
        comp[c]["frames"] += len(sub)
        comp[c]["abn_frames"] += int(sub.rgb_target_class2_present.sum())
        comp[c]["abn_px"] += float(sub.rgb_target_class2_pixels.sum())

out["A_slots_total"] = tot_a
out["A_not_in_E1000_total"] = tot_missing
out["A_not_in_E1000_share"] = tot_missing / tot_a
out["A_not_in_E1000_within_1s"] = tot_missing_le1s
out["per_pool_share_range"] = [min(p["share"] for p in out["pools"]), max(p["share"] for p in out["pools"])]
out["slot_label_composition"] = {
    c: {"slot_frames": v["frames"], "abnormal_frame_share": v["abn_frames"] / v["frames"],
        "abnormal_target_pixels_per_frame": v["abn_px"] / v["frames"]} for c, v in comp.items()}
ev_conf = ev
out["evaluation_frames"] = {"frames": len(ev_conf),
                            "abnormal_frame_share": float(ev_conf.rgb_target_class2_present.mean()),
                            "abnormal_target_pixels_per_frame": float(ev_conf.rgb_target_class2_pixels.mean())}
print(json.dumps({k: v for k, v in out.items() if k != "pools"}, indent=1))
Path("IEEE Access/analysis/slot_composition.json").write_text(json.dumps(out, indent=1))
