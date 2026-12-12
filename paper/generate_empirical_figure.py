"""Generate publication-grade vector PDF Figure 2 (empirical_summary.pdf)
directly from verified E004 and supplement_v05 artifacts via reproduce_tables.py.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_reproduce_output(text: str) -> tuple[dict, dict, dict]:
    replay: dict[tuple[str, str], dict] = {}
    live: dict[tuple[str, str], dict] = {}
    fresh: dict[tuple[str, str], dict] = {}
    section = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("REPLAY "):
            section = "replay"
            continue
        if line.startswith("LIVE "):
            section = "live"
            continue
        if line.startswith("NUCLEUS THROUGHPUT"):
            section = "nuc_sens"
            continue
        if line.startswith("FRESH REPLAY"):
            section = "fresh"
            continue
        parts = line.split("\t")
        if parts[0] in ("regime", "panel"):
            continue
        if section == "replay" and len(parts) >= 11:
            replay[(parts[0], parts[1])] = {
                "left": float(parts[2]),
                "right": float(parts[3]),
                "gap": float(parts[4]),
                "lo": float(parts[5]),
                "hi": float(parts[6]),
                "qwen25": float(parts[7]),
                "qwen3": float(parts[8]),
                "r1_qwen": float(parts[9]),
                "olmo2": float(parts[10]),
            }
        elif section == "live" and len(parts) >= 11:
            live[(parts[0], parts[1])] = {
                "tv": float(parts[2]),
                "kl": float(parts[3]),
                "gap": float(parts[4]),
                "lo": float(parts[5]),
                "hi": float(parts[6]),
                "qwen25": float(parts[7]),
                "qwen3": float(parts[8]),
                "r1_qwen": float(parts[9]),
                "olmo2": float(parts[10]),
            }
        elif section == "fresh" and len(parts) >= 5:
            fresh[(parts[0], parts[1])] = {
                "point": float(parts[2]),
                "lo": float(parts[3]),
                "hi": float(parts[4]),
            }
    return replay, live, fresh


def main() -> None:
    if len(sys.argv) < 4:
        print("Usage: generate_empirical_figure.py <e004_artifacts> <supplement_v05> <out_pdf>")
        sys.exit(1)
    e004_dir = Path(sys.argv[1])
    fresh_dir = Path(sys.argv[2])
    out_pdf = Path(sys.argv[3])
    repro = Path(__file__).resolve().parent / "reproduce_tables.py"
    out = subprocess.check_output(
        [sys.executable, "-B", str(repro), str(e004_dir), "--fresh", str(fresh_dir)],
        text=True,
    )
    replay, live, fresh = parse_reproduce_output(out)

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8.5,
        "axes.titlesize": 9.2,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # --- Panel (a): Held-out within-class objective gains (archive + fresh) ---
    groups = [
        ("Archive\n$T=0.5$\n(4 pairs)", replay[("t05", "EQWF B8 minus KL-Mean B8")], replay[("t05", "TV-Temp minus KL-Temp")], replay[("t05", "EQWF B8 minus TV-Temp")], False),
        ("Archive\n$T=1.0$\n(4 pairs)", replay[("t10", "EQWF B8 minus KL-Mean B8")], replay[("t10", "TV-Temp minus KL-Temp")], replay[("t10", "EQWF B8 minus TV-Temp")], False),
        ("Fresh $f64$\n$T=1.0$\n(2 pairs)", fresh[("equal_pair", "eqwf_b8_minus_kl_mean_b8")], fresh[("equal_pair", "tv_temp_minus_kl_temp")], fresh[("equal_pair", "eqwf_b8_minus_tv_temp")], True),
    ]

    x = np.arange(len(groups))
    w = 0.26
    c_b8 = "#1f6f9f"
    c_sc = "#d95f02"
    c_cr = "#6a51a3"

    for i, (label, d_b8, d_sc, d_cr, is_fresh) in enumerate(groups):
        b8_v = d_b8["point"] if is_fresh else d_b8["gap"]
        sc_v = d_sc["point"] if is_fresh else d_sc["gap"]
        cr_v = d_cr["point"] if is_fresh else d_cr["gap"]

        b8_err = [[b8_v - d_b8["lo"]], [d_b8["hi"] - b8_v]]
        sc_err = [[sc_v - d_sc["lo"]], [d_sc["hi"] - sc_v]]
        cr_err = [[cr_v - d_cr["lo"]], [d_cr["hi"] - cr_v]]

        ax1.bar(x[i] - w, b8_v, width=w, color=c_b8, alpha=0.9, label="EQWF B8 $-$ KL-Mean B8" if i == 0 else None, zorder=3)
        ax1.errorbar(x[i] - w, b8_v, yerr=b8_err, fmt="none", ecolor="black", elinewidth=0.9, capsize=2.2, zorder=4)

        ax1.bar(x[i], sc_v, width=w, color=c_sc, alpha=0.9, label="TV-Temp $-$ KL-Temp" if i == 0 else None, zorder=3)
        ax1.errorbar(x[i], sc_v, yerr=sc_err, fmt="none", ecolor="black", elinewidth=0.9, capsize=2.2, zorder=4)

        ax1.bar(x[i] + w, cr_v, width=w, color=c_cr, alpha=0.88, label="EQWF B8 $-$ TV-Temp" if i == 0 else None, zorder=3)
        ax1.errorbar(x[i] + w, cr_v, yerr=cr_err, fmt="none", ecolor="black", elinewidth=0.9, capsize=2.2, zorder=4)

        # Overlay individual model-pair dots
        if not is_fresh:
            for fk in ("qwen25", "qwen3", "r1_qwen", "olmo2"):
                ax1.scatter(x[i] - w, d_b8[fk], color="#08306b", s=11, zorder=5, linewidths=0.3, edgecolors="white")
                ax1.scatter(x[i], d_sc[fk], color="#7f2704", s=11, zorder=5, linewidths=0.3, edgecolors="white")
                ax1.scatter(x[i] + w, d_cr[fk], color="#3f007d", s=11, zorder=5, linewidths=0.3, edgecolors="white")
        else:
            for fk in ("qwen3", "olmo2"):
                ax1.scatter(x[i] - w, fresh[(fk, "eqwf_b8_minus_kl_mean_b8")]["point"], color="#08306b", s=13, zorder=5, linewidths=0.3, edgecolors="white")
                ax1.scatter(x[i], fresh[(fk, "tv_temp_minus_kl_temp")]["point"], color="#7f2704", s=13, zorder=5, linewidths=0.3, edgecolors="white")
                ax1.scatter(x[i] + w, fresh[(fk, "eqwf_b8_minus_tv_temp")]["point"], color="#3f007d", s=13, zorder=5, linewidths=0.3, edgecolors="white")

    ax1.axhline(0.0, color="black", linewidth=0.7, zorder=2)
    ax1.set_xticks(x)
    ax1.set_xticklabels([g[0] for g in groups])
    ax1.set_ylabel("Paired overlap difference (pp)")
    ax1.set_title("(a) Held-out replay contrasts (95% CIs, pair dots)")
    ax1.set_ylim(-1.8, 7.6)
    ax1.grid(axis="y", linestyle=":", alpha=0.45, zorder=1)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.9, edgecolor="none")

    # --- Panel (b): Live GB300 TV-Temp minus KL-Temp capped progress + pos-1/pos-5 ---
    regimes = [
        ("T0.5_p1.0", "$T=0.5$\n$p=1.0$"),
        ("T1.0_p1.0", "$T=1.0$\n$p=1.0$"),
        ("T1.0_p0.9", "$T=1.0$\n$p=0.9$"),
    ]
    xr = np.arange(len(regimes))
    cap_vals = [live[(r, "capped")]["gap"] for r, _ in regimes]
    cap_lo = [live[(r, "capped")]["gap"] - live[(r, "capped")]["lo"] for r, _ in regimes]
    cap_hi = [live[(r, "capped")]["hi"] - live[(r, "capped")]["gap"] for r, _ in regimes]

    ax2.bar(xr, cap_vals, width=0.46, color="#2ca25f", alpha=0.88, zorder=3, label="Capped progress (tok/round)")
    ax2.errorbar(xr, cap_vals, yerr=[cap_lo, cap_hi], fmt="none", ecolor="black", elinewidth=0.95, capsize=2.8, zorder=4)
    for i, (r, _) in enumerate(regimes):
        pair_vals = [live[(r, "capped")][fk] for fk in ("qwen25", "qwen3", "r1_qwen", "olmo2")]
        for pv in pair_vals:
            ax2.scatter(xr[i], pv, color="#00441b", s=13, zorder=5, linewidths=0.3, edgecolors="white")
        # Annotate point estimate cleanly above both upper CI and highest pair dot
        top_y = max(live[(r, "capped")]["hi"], max(pair_vals))
        ax2.text(xr[i], top_y + 0.016, f"+{cap_vals[i]:.3f}", ha="center", va="bottom", fontsize=7.5)

    ax2.axhline(0.0, color="black", linewidth=0.7, zorder=2)
    ax2.set_xticks(xr)
    ax2.set_xticklabels([lbl for _, lbl in regimes])
    ax2.set_ylabel("Capped progress gain (tok/round)")
    ax2.set_title("(b) Live GB300 TV-Temp $-$ KL-Temp")
    ax2.set_ylim(0.0, 0.46)
    ax2.grid(axis="y", linestyle=":", alpha=0.45, zorder=1)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.9, edgecolor="none")

    fig.tight_layout(pad=0.9)
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_pdf}")


if __name__ == "__main__":
    main()
