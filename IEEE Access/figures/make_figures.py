"""Figures 1-7 for the IEEE Access manuscript (T5, F1-F2).

Figs. 1-3 read only the frozen label-free manifests in upstream/manifests (no image, no label
pixel, no model output):
  Fig. 1  Population flow from the public download to the four confirmatory folds
  Fig. 2  Interleaving of released Training and Validation frames (one W-date; gap CDF)
  Fig. 3  Protocol diagram: P1T matched slot composition, P2/P2S fold maps, P0
Figs. 4-7 read only stored aggregate CSVs (no run directory, no checkpoint):
  Fig. 4  P1T matched / natural profile and paired contrasts at 2,000 updates
  Fig. 5  Forest of A-X, E1000-X, A-E1000 for DeepLab (2k, 10k), SegFormer-B0 and U-Net (10k)
  Fig. 6  P2 RGB levels with META5 / IR increments (joint Holm), P2S and P0 as reference points
  Fig. 7  Per-W abnormal IoU at 10k against reference support; A and X linked; method, location

Each figure is written as vector PDF (TrueType fonts embedded) and a 600-dpi PNG
preview. figure_manifest.json records input and output SHA-256.

Run with conda nia from /ssd1/choi/nia_develop:
    python "IEEE Access/figures/make_figures.py"
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.transforms  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import ConnectionPatch, FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path("/ssd1/choi/nia_develop")
OUT = ROOT / "IEEE Access/figures"
SRC = {
    "core_estimates": ROOT / "core222_analysis/results/primary_estimates.csv",
    "core_contrasts": ROOT / "core222_analysis/results/primary_contrasts.csv",
    "core_p2_holm": ROOT / "core222_analysis/results/p2_joint_holm.csv",
    "deeplab10k_contrasts": ROOT / "icce_2027/long_budget_analysis_20260920/primary_contrasts.csv",
    "extension10k_contrasts": ROOT / "icce_2027/model_extension_analysis_20261007/primary_contrasts.csv",
    "subgroup_per_W": ROOT / "IEEE Access/analysis/posthoc/subgroup_per_W.csv",
}
MAN = ROOT / "upstream/manifests"
SRC.update({
    "sources": MAN / "g0_sources.csv",
    "frame_support": MAN / "v2_c2_frame_support.csv.gz",
    "work_confirmatory": MAN / "v2_confirmatory_work_groups.csv",
    "work_development": MAN / "v2_development_work_groups.csv",
    "work_index": MAN / "v2_c2_work_index.csv",
    "p2_folds": MAN / "v2_p2_folds.csv",
    "p2s_folds": MAN / "v2_p2s_folds.csv",
    "c3_slots": MAN / "v2_c3_exposure_slots.csv.gz",
    "c3_pool_summary": MAN / "v2_c3_pool_summary.csv",
})

# IEEE: single column 3.5 in, double column 7.16 in, 8 pt text
SINGLE, DOUBLE = 3.5, 7.16
INK = "#191919"        # primary text / marks
INK_2 = "#666666"      # secondary text, reference points
GRID = "#d9d9d9"
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Nimbus Roman", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK_2, "axes.linewidth": 0.6,
    "xtick.color": INK_2, "ytick.color": INK_2, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
ERR = {"elinewidth": 0.9, "capsize": 2.0, "capthick": 0.9}

# Fig. 7: three validated hues (all-pairs CVD and normal-vision separation pass) + neutral gray,
# each paired with its own marker shape, so method identity never relies on color alone.
METHOD_STYLE = {
    "laser": ("#257de0", "^", "Laser welding"),
    "arc": ("#f47230", "s", "Arc welding"),
    "oxygen": ("#00b894", "D", "Oxygen cutting"),
    "MIG": ("#4d4d4d", "o", "MIG welding"),
}


def read(name: str) -> list[dict[str, str]]:
    with SRC[name].open(newline="") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(fig: plt.Figure, stem: str) -> list[Path]:
    paths = [OUT / f"{stem}.pdf", OUT / f"{stem}.png"]
    fig.savefig(paths[0], metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(paths[1])
    plt.close(fig)
    return paths


def zero_line(ax: plt.Axes, orientation: str = "v") -> None:
    kwargs = {"color": INK_2, "linewidth": 0.7, "linestyle": (0, (3, 2)), "zorder": 0}
    ax.axvline(0, **kwargs) if orientation == "v" else ax.axhline(0, **kwargs)


def light_grid(ax: plt.Axes, axis: str) -> None:
    ax.grid(axis=axis, color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)


# ----------------------------------------------------------------------------- Figs. 1-3 data

# Values stated in the manuscript (Section III, Table II, Section IV-A/B). The figures are drawn from the
# manifests and stop if any of these drifts.
EXPECTED = {
    "archives": 16, "image_archives": 8, "label_archives": 8,
    "pairs": 68_844, "pairs_training": 61_344, "pairs_validation": 7_500,
    "W": 60, "cells": 30, "eligible": 68_814, "excluded": 30,
    "dev_W": 12, "dev_cells": 6, "dev_training": 11_543, "dev_validation": 1_436,
    "conf_W": 48, "conf_cells": 24, "conf_training": 49_775, "conf_validation": 6_060,
    "fold_validation_min": 1_385, "fold_validation_max": 1_649,
    "gap_median_ms": 32.0, "gap_within_pct": (76.84, 94.88, 97.85, 99.83),
    "consecutive_median_ms": 63.0,
    "pool_min": 35_973, "pool_max": 38_331, "base_min": 31_101, "base_max": 34_354,
    "a_slots_within_1s_pct": 63.2,
}
GAP_MARKS_MS = (100, 500, 1000, 5000)
METHOD_CODE = {"1": ("MIG", "M"), "2": ("arc", "A"), "3": ("laser", "L"), "4": ("oxygen", "O")}
FOLD_FILL = ["#f2f2f2", "#bdbdbd", "#7a7a7a", "#3d3d3d"]     # P2/P2S folds 1-4, light to dark
FOLD_TEXT = [INK, INK, "white", "white"]
SLOT_BINS = [  # (label, fill, hatch, text colour)
    ("Same W, $\\delta \\leq$ 100 ms", "#262626", None, "white"),
    ("Same W, 100 < $\\delta \\leq$ 500 ms", "#6b6b6b", None, "white"),
    ("Same W, 500 ms < $\\delta \\leq$ 1 s", "#a8a8a8", None, INK),
    ("Same W, $\\delta$ > 1 s", "#dcdcdc", None, INK),
    ("Twin W (reserve)", "white", "//////", INK),
]


def _assert_equal(name: str, value: Any, expected: Any) -> None:
    if value != expected:
        raise RuntimeError(f"{name}: manifest gives {value!r}, manuscript states {expected!r}")


def _frames():  # noqa: ANN202 - pandas frame
    import pandas as pd

    fs = pd.read_csv(SRC["frame_support"], low_memory=False,
                     usecols=["pair_key", "work_id", "allocation", "rgb_primary_eligible", "capture_date",
                              "design_cell_id", "population", "epoch_ms", "proxy_segment"])
    if fs.rgb_primary_eligible.dtype != bool:
        raise RuntimeError("rgb_primary_eligible is not boolean")
    return fs


def _nearest_gap_ms(fs) -> tuple[list[float], list[float]]:  # noqa: ANN001
    """Gap from every released Validation RGB frame to the nearest same-W, same-date Training frame,
    and the gaps between consecutive released frames of one W and date (both allocations)."""
    import numpy as np

    gaps: list[float] = []
    consecutive: list[float] = []
    for _, g in fs.groupby(["work_id", "capture_date"], sort=True):
        train = np.sort(g.loc[g.allocation == "training", "epoch_ms"].to_numpy(dtype=float))
        if len(train) == 0:
            raise RuntimeError("W-date without Training frames")
        for t in np.sort(g.loc[g.allocation == "validation", "epoch_ms"].to_numpy(dtype=float)):
            i = int(np.searchsorted(train, t))
            near = [abs(train[j] - t) for j in (i - 1, i) if 0 <= j < len(train)]
            gaps.append(min(near))
        consecutive.extend(np.diff(np.sort(g.epoch_ms.to_numpy(dtype=float))).tolist())
    return gaps, consecutive


def _work_table():  # noqa: ANN202
    import pandas as pd

    conf = pd.read_csv(SRC["work_confirmatory"], dtype=str).assign(population="confirmatory")
    dev = pd.read_csv(SRC["work_development"], dtype=str).assign(population="development")
    work = pd.concat([conf, dev], ignore_index=True)
    p2 = pd.read_csv(SRC["p2_folds"], dtype=str)[["work_id", "p2_fold"]]
    p2s = pd.read_csv(SRC["p2s_folds"], dtype=str)[["work_id", "p2s_fold"]]
    work = work.merge(p2, on="work_id", how="left").merge(p2s, on="work_id", how="left")
    if work.work_id.nunique() != EXPECTED["W"] or work.design_cell_id.nunique() != EXPECTED["cells"]:
        raise RuntimeError("work table does not hold 60 W in 30 cells")
    if (work.groupby("design_cell_id").size() != 2).any():
        raise RuntimeError("a design cell does not hold exactly two W")
    conf_rows = work[work.population == "confirmatory"]
    if conf_rows.p2_fold.isna().any() or conf_rows.p2s_fold.isna().any():
        raise RuntimeError("confirmatory W without a fold")
    if work[work.population == "development"][["p2_fold", "p2s_fold"]].notna().any().any():
        raise RuntimeError("development W assigned to a fold")
    if (conf_rows.groupby("design_cell_id").p2_fold.nunique() != 2).any():
        raise RuntimeError("P2: twins share a fold")
    if (conf_rows.groupby("design_cell_id").p2s_fold.nunique() != 1).any():
        raise RuntimeError("P2S: twins split across folds")
    return work


def _box(ax: plt.Axes, x: float, y: float, w: float, title: str, body: list[str], *,
         dashed: bool = False, size: float = 7.0) -> tuple[float, float, float, float]:
    """Draw a box whose top-left corner is (x, y) in inches; return (x, y_bottom, w, h)."""
    line = size * 1.32 / 72.0
    h = 0.07 + line * (1 + len(body))
    ax.add_patch(FancyBboxPatch((x, y - h), w, h, boxstyle="round,pad=0,rounding_size=0.035",
                                fc="white", ec=INK, lw=0.7, ls=(0, (3, 2)) if dashed else "-"))
    ax.text(x + w / 2, y - 0.035 - line * 0.5, title, ha="center", va="center", fontsize=size,
            fontweight="bold", color=INK)
    for k, text in enumerate(body, start=1):
        ax.text(x + w / 2, y - 0.035 - line * (k + 0.5), text, ha="center", va="center", fontsize=size,
                color=INK)
    return x, y - h, w, h


def _arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float], *, dashed: bool = False) -> None:
    ax.annotate("", xy=end, xytext=start,
                arrowprops={"arrowstyle": "-|>", "lw": 0.7, "color": INK, "mutation_scale": 6,
                            "shrinkA": 0, "shrinkB": 0, "linestyle": (0, (3, 2)) if dashed else "-"})


def _line(ax: plt.Axes, xs: list[float], ys: list[float]) -> None:
    ax.plot(xs, ys, color=INK, lw=0.7, solid_capstyle="butt")


# ----------------------------------------------------------------------------- Fig. 1

def fig1() -> list[Path]:
    fs = _frames()
    with SRC["sources"].open(newline="") as handle:
        archives = [r for r in csv.DictReader(handle) if r["source_type"] == "archive"]
    _assert_equal("archives", len(archives), EXPECTED["archives"])
    _assert_equal("image archives", sum(r["content_kind"] == "image" for r in archives), EXPECTED["image_archives"])
    _assert_equal("label archives", sum(r["content_kind"] == "label" for r in archives), EXPECTED["label_archives"])
    _assert_equal("pairs", len(fs), EXPECTED["pairs"])
    _assert_equal("pairs training", int((fs.allocation == "training").sum()), EXPECTED["pairs_training"])
    _assert_equal("pairs validation", int((fs.allocation == "validation").sum()), EXPECTED["pairs_validation"])
    _assert_equal("W", fs.work_id.nunique(), EXPECTED["W"])
    _assert_equal("cells", fs.design_cell_id.nunique(), EXPECTED["cells"])
    el = fs[fs.rgb_primary_eligible]
    _assert_equal("eligible", len(el), EXPECTED["eligible"])
    _assert_equal("excluded", len(fs) - len(el), EXPECTED["excluded"])
    for pop, key in (("development", "dev"), ("confirmatory", "conf")):
        part = el[el.population == pop]
        _assert_equal(f"{pop} W", part.work_id.nunique(), EXPECTED[f"{key}_W"])
        _assert_equal(f"{pop} cells", part.design_cell_id.nunique(), EXPECTED[f"{key}_cells"])
        _assert_equal(f"{pop} training", int((part.allocation == "training").sum()), EXPECTED[f"{key}_training"])
        _assert_equal(f"{pop} validation", int((part.allocation == "validation").sum()), EXPECTED[f"{key}_validation"])
    work = _work_table()
    folds = dict(zip(work.work_id, work.p2_fold))
    conf_val = el[(el.population == "confirmatory") & (el.allocation == "validation")]
    per_fold = conf_val.work_id.map(folds).value_counts()
    _assert_equal("folds", sorted(per_fold.index), ["0", "1", "2", "3"])
    _assert_equal("fold validation min", int(per_fold.min()), EXPECTED["fold_validation_min"])
    _assert_equal("fold validation max", int(per_fold.max()), EXPECTED["fold_validation_max"])

    width, height = SINGLE, 3.84
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    n = lambda v: f"{v:,}"  # noqa: E731
    gap = 0.17
    main_w, side_x = 2.05, 2.2
    side_w = width - side_x - 0.03
    x0 = 0.03
    cx = x0 + main_w / 2
    _, b1, _, _ = _box(ax, x0, height - 0.03, width - 0.06, "Public download from AI Hub",
                       [f"{EXPECTED['archives']} archives ({EXPECTED['image_archives']} image, "
                        f"{EXPECTED['label_archives']} annotation)",
                        "Test allocation of the guide: not offered"])
    _, b2, _, _ = _box(ax, x0, b1 - gap, main_w, f"{n(EXPECTED['pairs'])} RGB–thermal pairs",
                       [f"Training {n(EXPECTED['pairs_training'])}, Validation {n(EXPECTED['pairs_validation'])}",
                        f"{EXPECTED['W']} W in {EXPECTED['cells']} design cells"])
    _arrow(ax, (cx, b1), (cx, b1 - gap))
    drop = 0.46
    el_train = EXPECTED["dev_training"] + EXPECTED["conf_training"]
    el_val = EXPECTED["dev_validation"] + EXPECTED["conf_validation"]
    _, b3, _, h3 = _box(ax, x0, b2 - drop, main_w, f"{n(EXPECTED['eligible'])} eligible RGB frames",
                        [f"Training {n(el_train)}, Validation {n(el_val)}"])
    _arrow(ax, (cx, b2), (cx, b2 - drop))
    ex_line = 6.5 * 1.32 / 72.0
    ex_h = 0.07 + ex_line * 2
    _box(ax, side_x, b2 - 0.2 + ex_h / 2, side_w, f"Excluded: {EXPECTED['excluded']} frames",
         ["ambiguous annotation"], size=6.5)
    _arrow(ax, (cx, b2 - 0.2), (side_x, b2 - 0.2))
    p0_h = 0.07 + ex_line * 2
    _box(ax, side_x, b3 + h3 / 2 + p0_h / 2, side_w, "P0 (descriptive)", ["released split, all 60 W"],
         dashed=True, size=6.5)
    _arrow(ax, (x0 + main_w, b3 + h3 / 2), (side_x, b3 + h3 / 2), dashed=True)

    col_w = (width - 0.06 - 0.1) / 2
    lx, rx = x0, x0 + col_w + 0.1
    split_y = b3 - gap * 0.9
    top4 = split_y - gap * 0.9
    _line(ax, [cx, cx], [b3, split_y])
    _line(ax, [lx + col_w / 2, rx + col_w / 2], [split_y, split_y])
    _arrow(ax, (lx + col_w / 2, split_y), (lx + col_w / 2, top4))
    _arrow(ax, (rx + col_w / 2, split_y), (rx + col_w / 2, top4))
    _, dev_b, _, dev_h = _box(ax, lx, top4, col_w, "Development",
                              [f"{EXPECTED['dev_W']} W ({EXPECTED['dev_cells']} cells)",
                               f"Training {n(EXPECTED['dev_training'])}",
                               f"Validation {n(EXPECTED['dev_validation'])}",
                               "Recipe checks and", "alarm threshold only"])
    _, conf_b, _, conf_h = _box(ax, rx, top4, col_w, "Confirmatory",
                                [f"{EXPECTED['conf_W']} W ({EXPECTED['conf_cells']} cells)",
                                 f"Training {n(EXPECTED['conf_training'])}",
                                 f"Validation {n(EXPECTED['conf_validation'])}"])
    _arrow(ax, (rx + col_w / 2, conf_b), (rx + col_w / 2, conf_b - gap))
    _box(ax, rx, conf_b - gap, col_w, "Four folds of 12 W",
         ["P1T: 1,385–1,649 Validation", "frames evaluated per fold", "P2: twins in different folds",
          "P2S: six whole cells per fold"])
    return save(fig, "fig1_population_flow")


# ----------------------------------------------------------------------------- Fig. 2

def fig2() -> list[Path]:
    import numpy as np

    fs = _frames()
    gaps, consecutive = _nearest_gap_ms(fs)
    gaps_a = np.asarray(gaps)
    _assert_equal("validation frames with a gap", len(gaps_a), EXPECTED["pairs_validation"])
    _assert_equal("median gap", float(np.median(gaps_a)), EXPECTED["gap_median_ms"])
    within = tuple(round(100.0 * float((gaps_a <= m).mean()), 2) for m in GAP_MARKS_MS)
    _assert_equal("share within marks", within, EXPECTED["gap_within_pct"])
    _assert_equal("consecutive median", float(np.median(consecutive)), EXPECTED["consecutive_median_ms"])
    if gaps_a.min() <= 0:
        raise RuntimeError("non-positive gap cannot be drawn on a log axis")

    # Example: the first W in identifier order, on its first capture date (a rule, not a choice).
    w_id = sorted(fs.work_id.unique())[0]
    first_date = sorted(fs.loc[fs.work_id == w_id, "capture_date"].unique())[0]
    day = fs[(fs.work_id == w_id) & (fs.capture_date == first_date)].sort_values("epoch_ms")
    t0 = day.epoch_ms.min()
    t_s = (day.epoch_ms - t0) / 1000.0
    is_val = (day.allocation == "validation").to_numpy()
    # Excerpt: the 5 s window of this W-date that holds the most Validation frames (illustrative;
    # panel (b) gives the distribution over all Validation frames).
    times = t_s.to_numpy()
    counts = [int(((times >= x - 0.25) & (times <= x + 4.75) & is_val).sum()) for x in times]
    best = times[int(np.argmax(counts))]
    zoom = (float(best) - 0.25, float(best) + 4.75)

    fig = plt.figure(figsize=(SINGLE, 3.45))
    gs = fig.add_gridspec(3, 1, height_ratios=[0.62, 0.62, 1.75], hspace=0.95)
    ax_day, ax_zoom, ax_cdf = (fig.add_subplot(gs[i]) for i in range(3))
    for ax, lw, rng in ((ax_day, 0.35, None), (ax_zoom, 0.9, zoom)):
        sel = np.ones(len(t_s), bool) if rng is None else ((t_s >= rng[0]) & (t_s <= rng[1])).to_numpy()
        ax.eventplot([t_s[sel & ~is_val].to_numpy(), t_s[sel & is_val].to_numpy()], lineoffsets=[1, 0],
                     linelengths=0.72, linewidths=lw, colors=[INK_2, INK])
        ax.set_yticks([1, 0], ["Training", "Validation"])
        ax.set_ylim(-0.6, 1.6)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    ax_day.set_xlim(-5, float(t_s.max()) + 5)
    ax_day.axvspan(*zoom, color="#bdbdbd", zorder=0, lw=0)
    ax_day.set_xlabel("Time since first frame (s)", labelpad=1)
    n_day, n_val = len(day), int(is_val.sum())
    ax_day.set_title(f"(a) {w_id}, first capture date: {n_day} frames, {n_val} in Validation", loc="left")
    ax_zoom.set_xlim(*zoom)
    ax_zoom.set_xlabel("Time since first frame (s); 5 s excerpt shaded above", labelpad=1)

    def ecdf(values: list[float]) -> tuple[np.ndarray, np.ndarray]:
        v = np.sort(np.asarray(values, float))
        return np.concatenate([[v[0]], v]), np.concatenate([[0.0], np.arange(1, len(v) + 1) / len(v)])

    x, y = ecdf(consecutive)
    ax_cdf.step(x, 100 * y, where="post", color=INK_2, lw=0.9, ls=(0, (3, 2)),
                label="Consecutive released frames")
    x, y = ecdf(gaps)
    ax_cdf.step(x, 100 * y, where="post", color=INK, lw=1.1,
                label="Validation to nearest Training")
    ax_cdf.set_xscale("log")
    ax_cdf.set_xlim(8, 2e4)
    ax_cdf.set_ylim(0, 102)
    ax_cdf.set_xticks([10, 32, 100, 500, 1000, 5000, 10000], ["10", "32", "100", "500", "1000", "5000", "10⁴"])
    ax_cdf.minorticks_off()
    light_grid(ax_cdf, "y")
    for mark, pct in zip(GAP_MARKS_MS, within):
        ax_cdf.plot(mark, pct, "o", ms=3.2, mfc="white", mec=INK, mew=0.8, zorder=3)
    ax_cdf.plot([8, 32, 32], [50, 50, 0], color=INK_2, lw=0.5, ls=(0, (1, 1.5)), zorder=1)
    labels = {100: "100 ms", 500: "500 ms", 1000: "1 s", 5000: "5 s"}
    pct = dict(zip(GAP_MARKS_MS, within))
    table = (f"With a Training frame within\n{labels[100]}: {pct[100]:.2f}%    {labels[1000]}: {pct[1000]:.2f}%\n"
             f"{labels[500]}: {pct[500]:.2f}%    {labels[5000]}: {pct[5000]:.2f}%")
    ax_cdf.text(0.985, 0.03, table, transform=ax_cdf.transAxes, ha="right", va="bottom", fontsize=6.5,
                color=INK, linespacing=1.25, bbox={"fc": "white", "ec": "none", "pad": 1.0})
    ax_cdf.set_xlabel("Gap within one W and capture date (ms, log scale)", labelpad=1)
    ax_cdf.set_ylabel("Cumulative share (%)")
    legend = ax_cdf.legend(loc="lower right", bbox_to_anchor=(1.0, 0.345), frameon=True, handlelength=2.0,
                           borderaxespad=0.1, framealpha=1.0, edgecolor="none", fancybox=False)
    legend.get_frame().set_linewidth(0)
    ax_cdf.set_title(f"(b) All {len(gaps):,} released Validation RGB frames", loc="left")
    return save(fig, "fig2_interleaving")


# ----------------------------------------------------------------------------- Fig. 3

def _slot_shares() -> tuple[dict[str, list[float]], dict[str, Any]]:
    """Share of matched slot frames by distance to the nearest evaluation frame of the same W and date,
    pooled over the 12 fold-replicate pools of the 2,000-update P1T matched block."""
    import numpy as np
    import pandas as pd

    fs = _frames()
    el = fs[fs.rgb_primary_eligible]
    ev = el[(el.population == "confirmatory") & (el.allocation == "validation")]
    ev_times = {k: np.sort(g.epoch_ms.to_numpy(float)) for k, g in ev.groupby(["work_id", "capture_date"])}
    meta = fs.set_index("pair_key")
    slots = pd.read_csv(SRC["c3_slots"], dtype={"outer_fold": str, "replicate": str})
    labels = {"adjacent": "A", "embargo_100ms": "E100", "embargo_500ms": "E500",
              "embargo_1000ms": "E1000", "w_excluded": "X"}
    shares: dict[str, list[float]] = {}
    within_1s_a = None
    for cond, short in labels.items():
        part = slots[slots.condition == cond]
        if cond == "w_excluded":
            if (part.work_id == part.test_work_id).any() or (part.slot_source != "same_design_cell_twin_reserve").any():
                raise RuntimeError("X slot from an evaluated W")
            shares[short] = [0.0, 0.0, 0.0, 0.0, 100.0]
            continue
        if (part.work_id != part.test_work_id).any():
            raise RuntimeError(f"{cond}: slot from another W")
        m = meta.loc[part.pair_key]
        delta = []
        for w, d, t in zip(m.work_id, m.capture_date, m.epoch_ms.astype(float)):
            v = ev_times.get((w, d))
            if v is None:
                delta.append(np.inf)
                continue
            i = int(np.searchsorted(v, t))
            delta.append(min(abs(v[j] - t) for j in (i - 1, i) if 0 <= j < len(v)))
        delta = np.asarray(delta)
        tau = {"embargo_100ms": 100, "embargo_500ms": 500, "embargo_1000ms": 1000}.get(cond)
        if tau is not None and (delta <= tau).any():
            raise RuntimeError(f"{cond}: slot frame inside its embargo")
        bins = [(delta <= 100), (delta > 100) & (delta <= 500), (delta > 500) & (delta <= 1000), delta > 1000]
        shares[short] = [100.0 * float(b.mean()) for b in bins] + [0.0]
        if cond == "adjacent":
            within_1s_a = round(100.0 * float((delta <= 1000).mean()), 1)
    _assert_equal("A slot frames within 1 s", within_1s_a, EXPECTED["a_slots_within_1s_pct"])
    summary = pd.read_csv(SRC["c3_pool_summary"])
    pool = summary.common_base_size + summary.exposure_slot_size
    _assert_equal("pool equals unique pool", bool((pool == summary.unique_pool_size).all()), True)
    _assert_equal("pool size constant within fold-replicate",
                  int(summary.groupby(["outer_fold", "replicate"]).unique_pool_size.nunique().max()), 1)
    info = {"pool_min": int(pool.min()), "pool_max": int(pool.max()),
            "base_min": int(summary.common_base_size.min()), "base_max": int(summary.common_base_size.max()),
            "slot_pct_min": float((summary.exposure_slot_size / pool).min() * 100),
            "slot_pct_max": float((summary.exposure_slot_size / pool).max() * 100),
            "eval_min": int(summary.test_support_frames.min()), "eval_max": int(summary.test_support_frames.max()),
            "pools": int(summary.groupby(["outer_fold", "replicate"]).ngroups)}
    for key in ("pool_min", "pool_max", "base_min", "base_max"):
        _assert_equal(key, info[key], EXPECTED[key])
    _assert_equal("evaluation frames min", info["eval_min"], EXPECTED["fold_validation_min"])
    _assert_equal("evaluation frames max", info["eval_max"], EXPECTED["fold_validation_max"])
    return shares, info


def fig3() -> list[Path]:
    shares, info = _slot_shares()
    work = _work_table()

    width, height = DOUBLE, 3.56
    fig = plt.figure(figsize=(width, height))

    def axes_in(left: float, bottom: float, w: float, h: float) -> plt.Axes:
        return fig.add_axes([left / width, bottom / height, w / width, h / height])

    # (a) matched pools -------------------------------------------------------
    rows = ["A", "E100", "E500", "E1000", "X"]
    ypos = {r: len(rows) - 1 - i for i, r in enumerate(rows)}
    a_bottom, a_h = 2.24, 0.98
    ax_base = axes_in(0.02, a_bottom, 1.22, a_h)
    ax_slot = axes_in(1.72, a_bottom, 3.9, a_h)
    ax_eval = axes_in(5.74, a_bottom, 1.40, a_h)
    for ax in (ax_base, ax_eval, ax_slot):
        ax.set_ylim(-0.55, len(rows) - 0.45)
    for ax in (ax_base, ax_eval):
        ax.set_xlim(0, 1)
        ax.axis("off")
    ax_base.add_patch(Rectangle((0.0, -0.45), 1.0, len(rows) - 0.1, fc=GRID, ec="none"))
    ax_base.text(0.5, (len(rows) - 1) / 2,
                 "Common base $B_f$\nTraining frames of\nthe 36 other W,\nminus twin reserves\n"
                 f"{info['base_min']:,}–{info['base_max']:,} per fold",
                 ha="center", va="center", fontsize=7, color=INK, linespacing=1.3)
    ax_eval.add_patch(Rectangle((0.0, -0.45), 1.0, len(rows) - 0.1, fc="white", ec=INK, lw=0.7))
    ax_eval.text(0.5, (len(rows) - 1) / 2,
                 "Evaluation frames\nValidation frames of\nthe 12 evaluated W\n"
                 f"{info['eval_min']:,}–{info['eval_max']:,} per fold,\nthe same in every row",
                 ha="center", va="center", fontsize=7, color=INK, linespacing=1.3)
    for r in rows:
        left = 0.0
        for share, (_, fc, hatch, tc) in zip(shares[r], SLOT_BINS):
            if share <= 0:
                continue
            ax_slot.barh(ypos[r], share, left=left, height=0.62, color=fc, hatch=hatch,
                         edgecolor="white" if hatch is None else INK_2, linewidth=0.6 if hatch is None else 0.4)
            if share >= 7:
                ax_slot.text(left + share / 2, ypos[r], f"{share:.1f}%", ha="center", va="center",
                             fontsize=6.5, color=tc,
                             bbox=None if hatch is None else {"fc": "white", "ec": "none", "pad": 0.5})
            left += share
    ax_slot.set_yticks([ypos[r] for r in rows], rows)
    ax_slot.tick_params(axis="y", length=0, pad=3)
    ax_slot.set_xlim(0, 100)
    ax_slot.set_xticks([0, 25, 50, 75, 100])
    ax_slot.set_xlabel(f"Share of slot frames (%), pooled over {info['pools']} fold–replicate pools", labelpad=1)
    ax_slot.spines["left"].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=fc, hatch=h, ec=INK_2 if h else "none", lw=0.4)
               for _, fc, h, _ in SLOT_BINS]
    fig.legend(handles, [lab for lab, *_ in SLOT_BINS], loc="lower center",
               bbox_to_anchor=((1.72 + 3.9 / 2) / width, (a_bottom + a_h + 0.02) / height), ncol=5,
               frameon=False, fontsize=6.5, handlelength=1.3, columnspacing=0.9, handletextpad=0.4,
               borderaxespad=0.0)
    fig.text(0.02 / width, (height - 0.02) / height,
             "(a) P1T matched pools: the common base plus slots; only the source of the slots changes",
             ha="left", va="top", fontsize=8, color=INK)

    # (b) fold maps and (c) P0 --------------------------------------------------
    dev = work[work.population == "development"]
    conf = work[work.population == "confirmatory"]
    dev_cells = (dev.groupby("design_cell_id").work_method.first().reset_index()
                 .sort_values(["work_method", "design_cell_id"]).design_cell_id.tolist())
    conf_cells = (conf.groupby("design_cell_id")[["p2s_fold", "work_method"]].first().reset_index()
                  .sort_values(["p2s_fold", "work_method", "design_cell_id"]).design_cell_id.tolist())
    col_w, cell_gap, block_gap, fold_gap, sq = 1.0, 0.18, 0.9, 0.35, 0.92
    xpos: dict[str, float] = {}
    x = 0.0
    for c in dev_cells:
        xpos[c] = x
        x += col_w + cell_gap
    x += block_gap
    prev_fold = None
    for c in conf_cells:
        fold = conf.loc[conf.design_cell_id == c, "p2s_fold"].iloc[0]
        if prev_fold is not None and fold != prev_fold:
            x += fold_gap
        prev_fold = fold
        xpos[c] = x
        x += col_w + cell_gap
    x_end = x - cell_gap
    x_min = -3.4
    b_h = 2.02
    ax = axes_in(0.0, 0.02, width, b_h)
    ax.set_xlim(x_min, x_end + 0.1)
    y_range = (x_end + 0.1 - x_min) * b_h / width          # equal units on both axes
    ax.set_ylim(-0.3, -0.3 + y_range)
    ax.axis("off")
    y_p0 = (0.85, -0.15)
    y_p2s = (3.95, 2.95)
    y_p2 = (6.25, 5.25)
    y_method = 7.65
    y_bracket = 8.2
    for c in dev_cells + conf_cells:
        twins = work[work.design_cell_id == c].sort_values("work_id")
        x0 = xpos[c]
        ax.text(x0 + col_w / 2, y_method, METHOD_CODE[twins.work_method.iloc[0]][1], ha="center", va="center",
                fontsize=6.5, color=INK)
        for (_, row), yb, ys in zip(twins.iterrows(), y_p2, y_p2s):
            for y0, fold in ((yb, row.p2_fold), (ys, row.p2s_fold)):
                if isinstance(fold, str):
                    k = int(fold)
                    ax.add_patch(Rectangle((x0 + (col_w - sq) / 2, y0), sq, sq, fc=FOLD_FILL[k], ec="none"))
                    ax.text(x0 + col_w / 2, y0 + sq / 2, str(k + 1), ha="center", va="center", fontsize=6.5,
                            color=FOLD_TEXT[k])
                else:
                    ax.add_patch(Rectangle((x0 + (col_w - sq) / 2, y0), sq, sq, fc="white", ec=INK_2, lw=0.4,
                                           hatch="//////"))
    x_bar0 = xpos[dev_cells[0]] + (col_w - sq) / 2
    x_bar1 = xpos[conf_cells[-1]] + (col_w + sq) / 2
    for y0, text, fc in ((y_p0[0], "Training: all eligible Training frames of the 60 W", GRID),
                         (y_p0[1], "Evaluation: all eligible Validation frames of the 60 W", "white")):
        ax.add_patch(Rectangle((x_bar0, y0), x_bar1 - x_bar0, sq, fc=fc, ec=INK if fc == "white" else "none",
                               lw=0.7))
        ax.text((x_bar0 + x_bar1) / 2, y0 + sq / 2, text, ha="center", va="center", fontsize=7, color=INK)
    lab_x = -0.45
    ax.text(lab_x, y_method, "Method", ha="right", va="center", fontsize=7, color=INK)
    for (y_lo, y_hi), text in ((y_p2, "P2 and P1T"), (y_p2s, "P2S"), (y_p0, "P0")):
        ax.text(lab_x, (min(y_lo, y_hi) + max(y_lo, y_hi) + sq) / 2, text, ha="right", va="center", fontsize=7,
                color=INK, fontweight="bold")
    for cells, text in ((dev_cells, f"Development: {len(dev_cells)} cells, used in no fold"),
                        (conf_cells, f"Confirmatory: {len(conf_cells)} cells, two W each (twins)")):
        x_a, x_b = xpos[cells[0]] + (col_w - sq) / 2, xpos[cells[-1]] + (col_w + sq) / 2
        ax.plot([x_a, x_a, x_b, x_b], [y_bracket, y_bracket + 0.2, y_bracket + 0.2, y_bracket], color=INK_2, lw=0.6)
        ax.text((x_a + x_b) / 2, y_bracket + 0.35, text, ha="center", va="bottom", fontsize=7, color=INK)
    ax.text(x_min, y_bracket + 1.65, "(b) Fold in which each W is held out "
            "(column: design cell; upper and lower square: its two W)",
            ha="left", va="top", fontsize=8, color=INK)
    ax.text(x_min, y_p0[0] + sq + 0.62, "(c) P0, the released split", ha="left", va="center", fontsize=8,
            color=INK)
    return save(fig, "fig3_protocols")


# ----------------------------------------------------------------------------- Fig. 4

CONDITIONS = [("adjacent", "A"), ("embargo_100ms", "E100"), ("embargo_500ms", "E500"),
              ("embargo_1000ms", "E1000"), ("w_excluded", "X")]
CONTRAST_LABEL = {
    "adjacent_minus_w_excluded": "A − X",
    "embargo_1000ms_minus_w_excluded": "E1000 − X",
    "adjacent_minus_embargo_1000ms": "A − E1000",
    "adjacent_minus_embargo_500ms": "A − E500",
    "adjacent_minus_embargo_100ms": "A − E100",
}


def fig4() -> list[Path]:
    est = read("core_estimates")
    con = read("core_contrasts")
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(DOUBLE, 2.35),
                                     gridspec_kw={"width_ratios": [1.0, 1.15], "wspace": 0.42})
    pools = [("P1T_matched", "Matched pool", -0.12, INK, INK),
             ("P1T_natural", "Natural pool", 0.12, "white", INK_2)]
    for cohort, label, dx, face, edge in pools:
        rows = {r["condition_or_input"]: r for r in est if r["cohort"] == cohort}
        xs, ys, lo, hi = [], [], [], []
        for i, (key, _) in enumerate(CONDITIONS):
            r = rows[key]
            xs.append(i + dx)
            ys.append(100 * float(r["estimate"]))
            lo.append(100 * (float(r["estimate"]) - float(r["ci95_W_low"])))
            hi.append(100 * (float(r["ci95_W_high"]) - float(r["estimate"])))
        ax_a.errorbar(xs, ys, yerr=[lo, hi], fmt="o", ms=4.5, mfc=face, mec=edge, mew=0.9,
                      ecolor=edge, label=label, zorder=3, **ERR)
    ax_a.set_xticks(range(len(CONDITIONS)), [c[1] for c in CONDITIONS])
    ax_a.set_xlim(-0.5, len(CONDITIONS) - 0.5)
    ax_a.set_ylabel("W-macro abnormal IoU (%)")
    ax_a.set_xlabel("Training exposure")
    light_grid(ax_a, "y")
    ax_a.legend(loc="lower left", frameon=False, handletextpad=0.3, borderaxespad=0.2)
    ax_a.set_title("(a) Level, 45 W, 95% W-bootstrap interval", loc="left")

    order = list(CONTRAST_LABEL)
    for cohort, label, dy, face, edge in [("P1T_matched", "Matched pool", -0.14, INK, INK),
                                         ("P1T_natural", "Natural pool", 0.14, "white", INK_2)]:
        rows = {r["contrast"]: r for r in con if r["cohort"] == cohort}
        for i, key in enumerate(order):
            if key not in rows:
                continue
            r = rows[key]
            m = 100 * float(r["mean_difference"])
            lo, hi = 100 * float(r["ci95_W_low"]), 100 * float(r["ci95_W_high"])
            ax_b.errorbar([m], [i + dy], xerr=[[m - lo], [hi - m]], fmt="o", ms=4.5, mfc=face,
                          mec=edge, mew=0.9, ecolor=edge, zorder=3, **ERR)
    zero_line(ax_b)
    ax_b.set_yticks(range(len(order)), [CONTRAST_LABEL[k] for k in order])
    ax_b.set_ylim(len(order) - 0.5, -0.5)
    ax_b.set_xlabel("Paired difference in W-macro abnormal IoU (pp)")
    light_grid(ax_b, "x")
    ax_b.text(0.99, 0.02, "Natural pool: A − X, E1000 − X, A − E1000 only", transform=ax_b.transAxes,
              ha="right", va="bottom", fontsize=6.5, color=INK_2)
    ax_b.set_title("(b) Paired contrasts, 95% W-bootstrap interval", loc="left")
    return save(fig, "fig4_p1t_profile")


# ----------------------------------------------------------------------------- Fig. 5

def fig5() -> list[Path]:
    core = {r["contrast"]: r for r in read("core_contrasts") if r["cohort"] == "P1T_matched"}
    deeplab10k = {r["contrast"]: r for r in read("deeplab10k_contrasts")}
    ext = {(r["model"], r["contrast"]): r for r in read("extension10k_contrasts")}
    groups = ["adjacent_minus_w_excluded", "embargo_1000ms_minus_w_excluded", "adjacent_minus_embargo_1000ms"]
    rows: list[tuple[str, str, float, float, float, bool]] = []
    for key in groups:
        r = core[key]
        rows.append((key, "DeepLab, 2k", 100 * float(r["mean_difference"]),
                     100 * float(r["ci95_W_low"]), 100 * float(r["ci95_W_high"]), False))
        r = deeplab10k[key]
        rows.append((key, "DeepLab, 10k", 100 * float(r["difference_10k"]),
                     100 * float(r["ci95_low"]), 100 * float(r["ci95_high"]), True))
        for model, label in (("segformer_b0", "SegFormer-B0, 10k"), ("unet_resnet50", "U-Net, 10k")):
            r = ext[(model, key)]
            rows.append((key, label, 100 * float(r["mean_difference"]),
                         100 * float(r["ci95_low"]), 100 * float(r["ci95_high"]), True))
    fig, ax = plt.subplots(figsize=(SINGLE, 3.1))
    y, ticks, labels, heads = 0.0, [], [], []
    for key in groups:
        heads.append((y, CONTRAST_LABEL[key]))
        y += 0.9
        for g, label, m, lo, hi, is10k in [r for r in rows if r[0] == key]:
            ax.errorbar([m], [y], xerr=[[m - lo], [hi - m]], fmt="o", ms=4.2,
                        mfc=INK if is10k else "white", mec=INK, mew=0.9, ecolor=INK, zorder=3, **ERR)
            ticks.append(y)
            labels.append(label)
            y += 1.0
        y += 0.5
    for yh, text in heads:
        ax.text(-0.02, yh + 0.2, text, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=8, fontweight="bold", color=INK)
    zero_line(ax)
    ax.set_yticks(ticks, labels)
    ax.set_ylim(y - 0.3, -0.6)
    ax.set_xlabel("Paired difference in W-macro abnormal IoU (pp)")
    light_grid(ax, "x")
    handles = [Line2D([], [], marker="o", ls="", mfc="white", mec=INK, ms=4.2, label="2,000 updates"),
               Line2D([], [], marker="o", ls="", mfc=INK, mec=INK, ms=4.2, label="10,000 updates")]
    ax.legend(handles=handles, loc="lower right", frameon=False, handletextpad=0.2, borderaxespad=0.1)
    return save(fig, "fig5_contrast_forest")


# ----------------------------------------------------------------------------- Fig. 6

def fig6() -> list[Path]:
    est = read("core_estimates")
    con = read("core_contrasts")
    holm = {r["hypothesis"]: float(r["Holm_adjusted_p"]) for r in read("core_p2_holm")}
    models = [("DeepLabV3-ResNet50", "DeepLab", "P2_DeepLab", "DeepLab"),
              ("SegFormer-MiT-B3", "SegFormer-B3", "P2_SegFormer", "SegFormer")]
    level_rows = [("P2", "rgb", "P2, RGB"), ("P2", "rgb_meta5", "P2, RGB + META5"),
                  ("P2", "rgb_global_ir", "P2, RGB + IR"), ("P2S", "rgb", "P2S, RGB"), ("P0", "rgb", "P0, RGB")]
    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(SINGLE, 4.0),
                                     gridspec_kw={"height_ratios": [1.65, 1.0], "hspace": 0.55})
    # Keep tick labels, Holm p values, and panel titles inside one column: the axes leave room for
    # the longest panel-(b) tick label on the left and the p values on the right, and the titles
    # start at the figure's left edge instead of the axes' left edge.
    fig.subplots_adjust(left=0.37, right=0.87)
    title_at_edge = lambda ax: matplotlib.transforms.blended_transform_factory(fig.transFigure, ax.transAxes)
    y, ticks, labels = 0.0, [], []
    heads = []
    for bundle, name, _, _ in models:
        heads.append((y, name))
        y += 0.9
        for cohort, key, label in level_rows:
            r = next(x for x in est if x["cohort"] == cohort and x["model_bundle"] == bundle
                     and x["condition_or_input"] == key)
            m = 100 * float(r["estimate"])
            lo, hi = 100 * float(r["ci95_W_low"]), 100 * float(r["ci95_W_high"])
            reference = cohort != "P2"
            ax_a.errorbar([m], [y], xerr=[[m - lo], [hi - m]], fmt="s" if reference else "o", ms=4.0,
                          mfc="white" if reference else INK, mec=INK_2 if reference else INK, mew=0.9,
                          ecolor=INK_2 if reference else INK, zorder=3, **ERR)
            ticks.append(y)
            labels.append(label)
            y += 1.0
        y += 0.5
    for yh, text in heads:
        ax_a.text(-0.02, yh + 0.2, text, transform=ax_a.get_yaxis_transform(), ha="right", va="center",
                  fontsize=8, fontweight="bold", color=INK)
    ax_a.set_yticks(ticks, labels)
    ax_a.set_ylim(y - 0.3, -0.6)
    ax_a.set_xlabel("W-macro abnormal IoU (%)")
    light_grid(ax_a, "x")
    ax_a.text(0.005, 1.03, "(a) Level, 95% W-bootstrap interval (P0: 56 W, others: 47 W)",
              transform=title_at_edge(ax_a), ha="left", va="bottom", fontsize=8, color=INK)

    y, ticks, labels = 0.0, [], []
    for bundle, name, cohort, holm_key in models:
        for key, label, hyp in (("rgb_meta5_minus_rgb", "META5 − RGB", "META5_minus_RGB"),
                                ("rgb_global_ir_minus_rgb", "IR − RGB", "global_IR_minus_RGB")):
            r = next(x for x in con if x["cohort"] == cohort and x["contrast"] == key)
            m = 100 * float(r["mean_difference"])
            lo, hi = 100 * float(r["ci95_W_low"]), 100 * float(r["ci95_W_high"])
            ax_b.errorbar([m], [y], xerr=[[m - lo], [hi - m]], fmt="o", ms=4.0, mfc=INK, mec=INK,
                          mew=0.9, ecolor=INK, zorder=3, **ERR)
            p = holm[f"{holm_key}_{hyp}"]
            ax_b.text(1.03, y, f"{p:.3f}", transform=ax_b.get_yaxis_transform(),
                      ha="left", va="center", fontsize=7, color=INK)
            ticks.append(y)
            labels.append(f"{name}: {label}")
            y += 1.0
        y += 0.4
    ax_b.text(1.03, -0.75, "Holm $p$", transform=ax_b.get_yaxis_transform(), ha="left", va="bottom",
              fontsize=7, color=INK_2)
    zero_line(ax_b)
    ax_b.set_yticks(ticks, labels)
    ax_b.set_ylim(y - 0.6, -0.6)
    ax_b.set_xlabel("Paired difference in W-macro abnormal IoU (pp)")
    light_grid(ax_b, "x")
    ax_b.text(0.005, 1.06, "(b) Context increments in P2, 47 W, joint Holm over four tests",
              transform=title_at_edge(ax_b), ha="left", va="bottom", fontsize=8, color=INK)
    return save(fig, "fig6_p2_context")


# ----------------------------------------------------------------------------- Fig. 7

def fig7() -> list[Path]:
    rows = [r for r in read("subgroup_per_W") if r["analysis"] == "P1T_10k"]
    models = ["DeepLab", "SegFormer-B0", "U-Net"]
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.45), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, model in zip(axes, models):
        per_w: dict[str, dict[str, object]] = {}
        for r in rows:
            if r["model"] != model or r["measure"] not in ("abnormal_iou_A_pct", "abnormal_iou_X_pct"):
                continue
            entry = per_w.setdefault(r["work_id"], {"support": float(r["support_abnormal_pixels"]),
                                                    "method": r["work_method"], "location": r["work_location"]})
            entry["A" if r["measure"].endswith("_A_pct") else "X"] = float(r["value"])
        assert len(per_w) == 45 and all("A" in e and "X" in e for e in per_w.values())
        for work_id, e in sorted(per_w.items()):
            color, marker, _ = METHOD_STYLE[e["method"]]
            ax.plot([e["support"]] * 2, [e["X"], e["A"]], color=color, lw=0.8, alpha=0.9, zorder=2,
                    solid_capstyle="butt")
            ax.plot([e["support"]], [e["A"]], marker="_", ms=5.5, mew=1.1, color=INK, zorder=3, ls="")
            indoor = e["location"] == "indoor"
            ax.plot([e["support"]], [e["X"]], marker=marker, ms=4.6, ls="", zorder=4,
                    mfc=color if indoor else "white", mec=INK if indoor else color,
                    mew=0.5 if indoor else 1.0)
        ax.set_xscale("log")
        ax.set_xlim(2, 3e4)
        ax.set_title(f"{model}, 10,000 updates", loc="left")
        ax.set_xlabel("Abnormal reference pixels per W")
        light_grid(ax, "y")
    axes[0].set_ylabel("Abnormal IoU per W (%)")
    axes[0].set_ylim(-3, 72)
    method_handles = [Line2D([], [], marker=m, ls="", mfc=c, mec=INK, mew=0.5, ms=4.6, label=lab)
                      for c, m, lab in METHOD_STYLE.values()]
    fig.legend(handles=method_handles, loc="lower left", ncol=4, frameon=False,
               bbox_to_anchor=(0.06, 1.0), handletextpad=0.25, columnspacing=1.0)
    fig.text(0.985, 1.035, "Marker: X (group excluded)   Tick: A (adjacent)   Filled: indoor   Open: outdoor",
             ha="right", va="center", fontsize=7, color=INK)
    return save(fig, "fig7_heterogeneity")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    outputs = fig1() + fig2() + fig3() + fig4() + fig5() + fig6() + fig7()
    manifest = {
        "script": str(Path(__file__).resolve().relative_to(ROOT)),
        "script_sha256": sha256(Path(__file__).resolve()),
        "inputs_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in SRC.values()},
        "outputs_sha256": {p.name: sha256(p) for p in outputs},
        "software": {"python": platform.python_version(), "matplotlib": matplotlib.__version__},
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (OUT / "figure_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for p in outputs:
        print("wrote", p.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
