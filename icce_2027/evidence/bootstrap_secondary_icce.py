"""W-cluster bootstrap + sign-flip for secondary endpoints, frozen recipe:
seed-mean within W -> resample W (10,000 reps, seed 20260804);
sign-flip permutation 100,000 draws, seed 20260805."""
import csv, collections, statistics as st, numpy as np

SRC="/ssd1/choi/nia_develop/core222_analysis/evidence/leakage72_official_aggregate/leakage_per_w.csv"
rows=list(csv.DictReader(open(SRC)))
M=["abnormal_iou","abnormal_dice","normal_iou","spatter_mIoU","three_class_mIoU",
   "background_iou","frame_pr_auc","component_overlap_recall","centroid_f1"]
pos=sorted({r["work_id"] for r in rows if r["abnormal_reference_positive"]=="True"})
byvw=collections.defaultdict(list)
for r in rows:
    if r["work_id"] in set(pos): byvw[(r["variant"],r["work_id"])].append(r)
sm={(v,w):{m:st.fmean([float(r[m]) for r in rs]) for m in M} for (v,w),rs in byvw.items()}

rng_b=np.random.default_rng(20260804); rng_p=np.random.default_rng(20260805)
B,P=10000,100000
n=len(pos)
print(f"{'endpoint':<26}{'A':>10}{'W-excl':>10}{'A-W':>10}{'95% CI low':>12}{'high':>10}{'signflip p':>12}")
for m in M:
    a=np.array([sm[("adjacent",w)][m] for w in pos])
    x=np.array([sm[("w_excluded",w)][m] for w in pos])
    d=a-x
    idx=rng_b.integers(0,n,size=(B,n))
    bs=d[idx].mean(axis=1)
    lo,hi=np.percentile(bs,[2.5,97.5])
    signs=rng_p.choice([-1.0,1.0],size=(P,n))
    null=(signs*d).mean(axis=1)
    p=(np.sum(np.abs(null)>=abs(d.mean()))+1)/(P+1)
    star="" if lo<=0<=hi else "  *"
    print(f"{m:<26}{a.mean():>10.5f}{x.mean():>10.5f}{d.mean():>+10.5f}{lo:>+12.5f}{hi:>+10.5f}{p:>12.5f}{star}")
print("\n* = 95% W-bootstrap interval excludes zero. Secondary endpoints are exploratory;")
print("  the frozen Holm family does not cover them.")
