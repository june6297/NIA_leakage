"""Read-only re-aggregation of frozen P1T per-W rows for ICCE reporting.
Follows the frozen order: seed-mean within W, then macro over reference-positive W.
No source artifact is modified.
"""
import csv, collections, statistics as st

SRC = "/ssd1/choi/nia_develop/core222_analysis/evidence/leakage72_official_aggregate/leakage_per_w.csv"
rows = list(csv.DictReader(open(SRC)))

def f(x):
    return float(x) if x not in ("", "None", "nan") else float("nan")

METRICS = ["abnormal_iou","normal_iou","background_iou","spatter_mIoU","three_class_mIoU",
           "abnormal_dice","frame_pr_auc","component_overlap_recall","centroid_f1"]

# reference-positive support for the primary endpoint
pos = {r["work_id"] for r in rows if r["abnormal_reference_positive"] == "True"}
print(f"reference-positive W: {len(pos)}   all W: {len({r['work_id'] for r in rows})}")

# seed-mean within W, per variant
sm = collections.defaultdict(dict)   # variant -> W -> {metric: seed-mean}
byvw = collections.defaultdict(list)
for r in rows:
    byvw[(r["variant"], r["work_id"])].append(r)
for (v, w), rs in byvw.items():
    sm[v][w] = {m: st.fmean([f(r[m]) for r in rs]) for m in METRICS}

VARS = ["adjacent","embargo_1000ms","w_excluded"]

print("\n=== A. W-macro absolute, reference-positive W (n=%d) ===" % len(pos))
hdr = f"{'metric':<26}" + "".join(f"{v:>16}" for v in VARS) + f"{'A - W':>12}"
print(hdr)
res = {}
for m in METRICS:
    vals = {v: st.fmean([sm[v][w][m] for w in pos]) for v in VARS}
    res[m] = vals
    d = vals["adjacent"] - vals["w_excluded"]
    print(f"{m:<26}" + "".join(f"{vals[v]:>16.5f}" for v in VARS) + f"{d:>+12.5f}")

# global pooled (confusion-pooled over ALL W) vs W-macro
print("\n=== B. Global-pooled vs W-macro abnormal IoU ===")
print(f"{'variant':<18}{'W-macro':>10}{'global-pooled':>16}{'gap (pp)':>12}")
for v in VARS:
    tp = sum(f(r["abnormal_tp"]) for r in rows if r["variant"] == v) / 3
    fp = sum(f(r["abnormal_fp"]) for r in rows if r["variant"] == v) / 3
    fn = sum(f(r["abnormal_fn"]) for r in rows if r["variant"] == v) / 3
    g = tp / (tp + fp + fn)
    wm = res["abnormal_iou"][v]
    print(f"{v:<18}{wm:>10.5f}{g:>16.5f}{100*(g-wm):>12.2f}")

# class prevalence and object size
print("\n=== C. Target prevalence and object size (label-side, condition-independent) ===")
one = [r for r in rows if r["variant"] == "adjacent" and r["seed"] == "17" ]
tot_valid = sum(f(r["valid_pixels"]) for r in one)
tot_abn = sum(f(r["abnormal_gt_pixels"]) for r in one)
tot_nrm = sum(f(r["normal_gt_pixels"]) for r in one)
print(f"valid pixels            {tot_valid:,.0f}")
print(f"abnormal reference px   {tot_abn:,.0f}  = {100*tot_abn/tot_valid:.4f}% of valid")
print(f"normal   reference px   {tot_nrm:,.0f}  = {100*tot_nrm/tot_valid:.4f}% of valid")
print(f"frames                  {sum(f(r['frame_count']) for r in one):,.0f}")

bins = ["tiny","small","medium","large"]
cnt = {b: sum(f(r[f"size_{b}_reference_components"]) for r in one) for b in bins}
tc = sum(cnt.values())
print(f"\nreference abnormal components by size (640x480), total {tc:,.0f}")
cum = 0
for b in bins:
    cum += cnt[b]
    print(f"  {b:<7} {cnt[b]:>8,.0f}  {100*cnt[b]/tc:>6.2f}%   cumulative {100*cum/tc:>6.2f}%")

# per-W abnormal support distribution
sup = sorted(f(r["abnormal_gt_pixels"]) for r in one if r["abnormal_reference_positive"] == "True")
print(f"\nper-W abnormal reference pixels: min {sup[0]:.0f}, median {st.median(sup):.0f}, max {sup[-1]:,.0f}")

# paired direction on the focal contrast
print("\n=== D. Focal contrast direction across W ===")
for m in ["abnormal_iou","spatter_mIoU","three_class_mIoU","centroid_f1","frame_pr_auc","component_overlap_recall"]:
    d = [sm["adjacent"][w][m] - sm["w_excluded"][w][m] for w in pos]
    p = sum(1 for x in d if x > 0); n = sum(1 for x in d if x < 0); z = sum(1 for x in d if x == 0)
    print(f"{m:<26} mean {st.fmean(d):>+9.5f}  median {st.median(d):>+9.5f}  +{p:>3} / -{n:>3} / 0:{z}")
