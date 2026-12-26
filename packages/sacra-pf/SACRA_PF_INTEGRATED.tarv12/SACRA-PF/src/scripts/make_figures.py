"""Publication figures from results/summary.json (+ raw record dumps).

Outputs to figures/: six 300-dpi PNGs used by both documentation PDFs.
Style: constrained_layout, no tight_layout, legends outside crowded axes.
"""
import json
import os
import sys
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
for fp in ("/usr/share/fonts/truetype/chinese/NotoSansSC-Regular.ttf",
           "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
    if os.path.exists(fp):
        fm.fontManager.addfont(fp)
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Noto Sans SC"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams.update({"figure.dpi": 300, "savefig.dpi": 300,
                     "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})

def _find_root():
    """Walk up to the directory holding data/reference (works for the repo
    layout scripts/ at root AND the packaged layout src/scripts/)."""
    p = os.path.dirname(os.path.abspath(__file__))
    for _ in range(4):
        p = os.path.dirname(p)
        if os.path.exists(os.path.join(p, "data", "reference", "dags.csv")):
            return p
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


ROOT = _find_root()
import os as _os
RES = _os.environ.get("SACRA_RESULTS", os.path.join(ROOT, "results"))
FIG = _os.environ.get("SACRA_FIGURES", os.path.join(ROOT, "figures"))
TARGET = 0.975

SACRA = "SACRA-PF"
BASELINES = ["DDPG-TTORA", "Robust-TTS", "REGAIL", "DOMDRL", "CoTOP",
             "MORL-TBER", "EMOTO", "Dist-TD3"]
ABLATIONS = ["ABL-no-conformal", "ABL-no-pareto", "ABL-no-handover",
             "ABL-no-two-timescale"]
ABL_LBL = {"ABL-no-conformal": "w/o conformal", "ABL-no-pareto": "w/o Pareto",
           "ABL-no-handover": "w/o handover",
           "ABL-no-two-timescale": "w/o two-timescale"}


def load():
    rows = json.load(open(os.path.join(RES, "summary.json")))
    by = {}
    for r in rows:
        by[(r["method"], r["density"])] = r
    return rows, by


def dens_list(by, methods):
    ds = sorted({d for (m, d) in by if m in methods})
    return ds


def err(ax, xs, ys, cis, color, label, ls="-", marker="o", ms=4, lw=1.6, z=3):
    lo = [y - (c[0] if c else y) for y, c in zip(ys, cis)]
    hi = [(c[1] if c else y) - y for y, c in zip(ys, cis)]
    ax.errorbar(xs, ys, yerr=[lo, hi], color=color, label=label, ls=ls,
                marker=marker, ms=ms, lw=lw, capsize=2, zorder=z)


def fig_coverage(by):
    ds = dens_list(by, [SACRA] + ABLATIONS)
    fig, ax = plt.subplots(figsize=(5.4, 3.4), constrained_layout=True)
    styles = {SACRA: ("#1f77b4", "-", "o", 2.2),
              "ABL-no-conformal": ("#d62728", "--", "s", 1.4),
              "ABL-no-pareto": ("#2ca02c", "--", "^", 1.4),
              "ABL-no-handover": ("#9467bd", "--", "D", 1.4),
              "ABL-no-two-timescale": ("#ff7f0e", "--", "v", 1.4)}
    for m in [SACRA] + ABLATIONS:
        xs, ys, cis = [], [], []
        for d in ds:
            r = by.get((m, d))
            if r is None or r.get("coverage") != r.get("coverage"):
                continue
            ci = r.get("coverage_pooled_ci")
            xs.append(d)
            ys.append(100 * r.get("coverage_pooled", r["coverage"]))
            cis.append((100 * ci[0], 100 * ci[1]) if ci else None)
        c, ls, mk, lw = styles[m]
        lbl = m if m == SACRA else ABL_LBL[m]
        err(ax, xs, ys, cis, c, lbl, ls=ls, marker=mk, lw=lw,
            z=5 if m == SACRA else 3)
    ax.axhline(100 * TARGET, color="k", ls=":", lw=1.2)
    ax.text(ds[-1], 100 * TARGET + 0.6, "97.5% target", fontsize=8,
            ha="right", va="bottom")
    ax.set_xlabel("Vehicle density (vehicles)")
    ax.set_ylabel("Joint coverage among executed (%)")
    ax.set_ylim(0, 104)
    ax.legend(fontsize=7.5, loc="center left", framealpha=0.9)
    fig.savefig(os.path.join(FIG, "fig_coverage.png"))
    plt.close(fig)


def fig_service(by):
    ms = [SACRA] + BASELINES + ABLATIONS
    ds = dens_list(by, ms)
    fig, ax = plt.subplots(figsize=(5.6, 3.4), constrained_layout=True)
    palette = plt.cm.tab20(np.linspace(0, 1, 20))
    ax.plot(ds, [100 * by[(SACRA, d)]["R_service"] for d in ds], color="#1f77b4",
            lw=2.4, marker="o", ms=4, label=SACRA, zorder=6)
    for i, m in enumerate(BASELINES):
        if (m, ds[0]) not in by:
            continue
        ax.plot(ds, [100 * by[(m, d)]["R_service"] for d in ds],
                color=palette[2 * i + 1], lw=1.0, marker=".", ms=3,
                alpha=0.85, label=m)
    for i, m in enumerate(ABLATIONS):
        if (m, ds[0]) not in by:
            continue
        ax.plot(ds, [100 * by[(m, d)]["R_service"] for d in ds],
                color=palette[2 * i + 8], lw=1.2, ls="--", marker="x", ms=3.5,
                alpha=0.9, label=ABL_LBL[m])
    ax.set_xlabel("Vehicle density (vehicles)")
    ax.set_ylabel("R_service among admitted (%)")
    ax.set_ylim(0, 104)
    ax.legend(fontsize=6.4, ncol=2, loc="lower left", framealpha=0.9)
    fig.savefig(os.path.join(FIG, "fig_service.png"))
    plt.close(fig)


def fig_delay_energy(by):
    ms = [SACRA] + BASELINES[:4] + ABLATIONS
    ds = dens_list(by, ms)
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), constrained_layout=True)
    for m in ms:
        if (m, ds[0]) not in by:
            continue
        ys = [by[(m, d)]["mean_delay"] for d in ds]
        ci = [by[(m, d)].get("mean_delay_ci") for d in ds]
        ye = [by[(m, d)]["mean_energy"] for d in ds]
        cie = [by[(m, d)].get("mean_energy_ci") for d in ds]
        if m == SACRA:
            err(axes[0], ds, ys, ci, "#1f77b4", SACRA, lw=2.2, z=6)
            err(axes[1], ds, ye, cie, "#1f77b4", SACRA, lw=2.2, z=6)
        elif m in ABLATIONS:
            err(axes[0], ds, ys, ci, None, ABL_LBL[m], ls="--", lw=1.1)
            err(axes[1], ds, ye, cie, None, ABL_LBL[m], ls="--", lw=1.1)
        else:
            err(axes[0], ds, ys, ci, None, m, ls=":", lw=1.0)
            err(axes[1], ds, ye, cie, None, m, ls=":", lw=1.0)
    axes[0].set_xlabel("Vehicle density"); axes[0].set_ylabel("Mean realised delay (s)")
    axes[1].set_xlabel("Vehicle density"); axes[1].set_ylabel("Mean realised energy (J)")
    axes[0].legend(fontsize=6.2, loc="upper left")
    axes[1].legend(fontsize=6.2, loc="upper left")
    fig.savefig(os.path.join(FIG, "fig_delay_energy.png"))
    plt.close(fig)


def fig_ablation(by):
    d = 90
    ms = [SACRA] + ABLATIONS
    if (SACRA, d) not in by:
        d = dens_list(by, ms)[-1]
    metrics = [("R_service", "R_service"), ("R_adm", "R_adm"),
               ("coverage_pooled", "joint coverage")]
    x = np.arange(len(metrics))
    w = 0.15
    fig, ax = plt.subplots(figsize=(5.8, 3.3), constrained_layout=True)
    cols = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]
    for i, m in enumerate(ms):
        r = by.get((m, d))
        if r is None:
            continue
        vals = [100 * r.get(k, np.nan) for k, _ in metrics]
        ax.bar(x + (i - 2) * w, vals, w, label=(m if m == SACRA else ABL_LBL[m]),
               color=cols[i], alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in metrics])
    ax.set_ylabel("Value (%)")
    ax.set_title(f"Ablation study at density {d}", fontsize=10)
    ax.legend(fontsize=7, loc="lower left")
    fig.savefig(os.path.join(FIG, "fig_ablation.png"))
    plt.close(fig)


def fig_score_dist():
    p = os.path.join(RES, "raw", f"records_{SACRA}_90.npy")
    if not os.path.exists(p):
        ds = sorted(f for f in os.listdir(os.path.join(RES, "raw"))
                    if f.startswith("records_")) if os.path.isdir(os.path.join(RES, "raw")) else []
        if not ds:
            return
        p = os.path.join(RES, "raw", ds[0])
    arr = np.load(p)          # cols: ctx,t_hat,e_hat,t_real,e_real,deadline,t_bound,e_bound
    t_m = arr[:, 6] - arr[:, 3]      # t_bound - t_real
    e_m = arr[:, 7] - arr[:, 4]      # e_bound - e_real
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), constrained_layout=True)
    axes[0].hist(t_m, bins=40, color="#1f77b4", alpha=0.85)
    axes[0].axvline(0, color="#d62728", lw=1.4, ls="--")
    axes[0].set_xlabel("Calibrated time headroom  $T^+-T$  (s)")
    axes[0].set_ylabel("Executed workflows")
    axes[1].hist(e_m, bins=40, color="#2ca02c", alpha=0.85)
    axes[1].axvline(0, color="#d62728", lw=1.4, ls="--")
    axes[1].set_xlabel("Calibrated energy headroom  $E^+-E$  (J)")
    cov = float(np.mean((t_m >= 0) & (e_m >= 0)))
    fig.suptitle(f"Calibrated headroom on executed workflows (joint coverage "
                 f"{100*cov:.2f}%)", fontsize=9.5)
    fig.savefig(os.path.join(FIG, "fig_score_dist.png"))
    plt.close(fig)


def fig_runtime(by):
    ms = [SACRA] + BASELINES + ABLATIONS
    ms = [m for m in ms if (m, 90) in by or (m, 30) in by]
    vals, labels = [], []
    for m in ms:
        d = 90 if (m, 90) in by else 30
        vals.append(max(by[(m, d)]["decide_ms"], 1e-3))
        labels.append(m if m == SACRA else
                      (ABL_LBL[m] if m in ABL_LBL else m))
    fig, ax = plt.subplots(figsize=(6.2, 3.2), constrained_layout=True)
    cols = ["#1f77b4" if l == SACRA else ("#ff7f0e" if l in ABL_LBL.values()
                                          else "#7f7f7f") for l in labels]
    ax.bar(range(len(vals)), vals, color=cols, alpha=0.9)
    ax.set_yscale("log")
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, rotation=38, ha="right", fontsize=7)
    ax.set_ylabel("Mean per-arrival decision time (ms, log)")
    fig.savefig(os.path.join(FIG, "fig_runtime.png"))
    plt.close(fig)


def fig_admission(by):
    """Headline: admission rate vs density, all methods."""
    ms = [SACRA] + BASELINES + ABLATIONS
    ds = dens_list(by, ms)
    fig, ax = plt.subplots(figsize=(5.8, 3.4), constrained_layout=True)
    palette = plt.cm.tab20(np.linspace(0, 1, 20))
    cis = [by[(SACRA, d)].get("R_adm_ci") for d in ds]
    err(ax, ds, [100 * by[(SACRA, d)]["R_adm"] for d in ds],
        [(100 * c[0], 100 * c[1]) if c else None for c in cis],
        "#1f77b4", SACRA, lw=2.4, z=6)
    for i, m in enumerate(BASELINES):
        if (m, ds[0]) not in by:
            continue
        cis = [by[(m, d)].get("R_adm_ci") for d in ds]
        err(ax, ds, [100 * by[(m, d)]["R_adm"] for d in ds],
            [(100 * c[0], 100 * c[1]) if c else None for c in cis],
            palette[2 * i + 1], m, lw=1.0, marker=".", ms=3, z=3)
    for i, m in enumerate(ABLATIONS):
        if (m, ds[0]) not in by:
            continue
        ax.plot(ds, [100 * by[(m, d)]["R_adm"] for d in ds],
                color=palette[2 * i + 8], lw=1.1, ls="--", marker="x",
                ms=3.5, alpha=0.9, label=ABL_LBL[m], zorder=2)
    ax.set_xlabel("Vehicle density (vehicles)")
    ax.set_ylabel("Admission rate  R_adm (%)")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=6.4, ncol=2, loc="lower right", framealpha=0.9)
    fig.savefig(os.path.join(FIG, "fig_admission.png"))
    plt.close(fig)


def main():
    os.makedirs(FIG, exist_ok=True)
    rows, by = load()
    fig_admission(by)
    fig_coverage(by)
    fig_service(by)
    fig_delay_energy(by)
    fig_ablation(by)
    fig_score_dist()
    fig_runtime(by)
    for f in sorted(os.listdir(FIG)):
        print("figure:", f)


if __name__ == "__main__":
    main()
