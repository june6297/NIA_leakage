"""Temporal structure of W-date sequences (label-free, manifest only).

Proxy segments: maximal runs of frames of one W and date whose consecutive gaps are
<= 5 s (evaluation_protocol_v2.yaml: proxy_segment_gap_ms = 5000).
Run from /ssd1/choi/nia_develop with conda env `nia`:
  python "IEEE Access/analysis/sequence_structure.py"
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

fs = pd.read_csv("upstream/manifests/v2_c2_frame_support.csv.gz",
                 usecols=["pair_key", "work_id", "allocation", "capture_date", "epoch_ms",
                          "proxy_segment", "population"])
g = fs.groupby(["work_id", "capture_date"])
span_s = (g.epoch_ms.max() - g.epoch_ms.min()) / 1000.0
frames = g.size()
segs = fs.groupby(["work_id", "capture_date"]).proxy_segment.nunique()
seg_alloc = fs.groupby(["work_id", "capture_date", "proxy_segment"]).allocation.nunique()
vs = fs[fs.allocation == "validation"].merge(
    seg_alloc.rename("n_alloc").reset_index(), on=["work_id", "capture_date", "proxy_segment"])
seg_span = fs.groupby(["work_id", "capture_date", "proxy_segment"]).epoch_ms.agg(lambda x: (x.max() - x.min()) / 1000.0)
out = {
    "W_date_groups": int(len(span_s)),
    "W_date_span_s": {"median": float(span_s.median()), "p25": float(span_s.quantile(.25)),
                       "p75": float(span_s.quantile(.75)), "min": float(span_s.min()), "max": float(span_s.max())},
    "frames_per_W_date": {"median": float(frames.median()), "min": int(frames.min()), "max": int(frames.max())},
    "proxy_segments_total": int(seg_span.size),
    "proxy_segments_per_W_date_median": float(segs.median()),
    "proxy_segment_span_s": {"median": float(seg_span.median()), "p75": float(seg_span.quantile(.75)),
                              "max": float(seg_span.max())},
    "validation_frames_in_segments_with_training_frames": float((vs.n_alloc == 2).mean()),
    "validation_frames": int(len(vs)),
}
print(json.dumps(out, indent=1))
Path("IEEE Access/analysis/sequence_structure.json").write_text(json.dumps(out, indent=1))

# E1000 matched slot frames: do they share a proxy segment (burst) with an evaluation frame?
slots = pd.read_csv("upstream/manifests/v2_c3_exposure_slots.csv.gz")
folds = pd.read_csv("upstream/manifests/v2_p2_folds.csv")
conf_w = set(folds.work_id)
elig = pd.read_csv("upstream/manifests/v2_c2_frame_support.csv.gz",
                   usecols=["pair_key", "rgb_primary_eligible"]).set_index("pair_key").rgb_primary_eligible
ev = fs[(fs.allocation == "validation") & fs.work_id.isin(conf_w)]
ev = ev[elig.loc[ev.pair_key].values]
ev_segs = set(zip(ev.work_id, ev.capture_date, ev.proxy_segment))
ev_dates = set(zip(ev.work_id, ev.capture_date))
meta = fs.set_index("pair_key")
res = {}
for cond in ["adjacent", "embargo_1000ms"]:
    k = slots.loc[(slots.condition == cond) & (slots.replicate == 0), "pair_key"]
    m = meta.loc[k]
    same_seg = [(w, d, s) in ev_segs for w, d, s in zip(m.work_id, m.capture_date, m.proxy_segment)]
    same_date = [(w, d) in ev_dates for w, d in zip(m.work_id, m.capture_date)]
    res[cond] = {"slot_frames_replicate0": int(len(m)),
                 "share_in_burst_with_evaluation_frame": float(np.mean(same_seg)),
                 "share_on_date_with_evaluation_frame": float(np.mean(same_date))}
out["matched_slots_vs_evaluation_bursts"] = res
print(json.dumps(res, indent=1))
Path("IEEE Access/analysis/sequence_structure.json").write_text(json.dumps(out, indent=1))
