"""Publication-grade offline Matplotlib figures for the capstone report.

Uses clean English/mathematical axis labels so figures never suffer missing CJK glyphs,
and a colorblind-safe academic palette (Okabe-Ito / Tol inspired).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

# Colorblind-safe academic palette
PALETTE = {
    "midterm_nls": "#7f8c8d",
    "capstone_nls": "#95a5a6",
    "midterm_winner": "#d55e00",
    "ablation_huber_outer": "#e69f00",
    "ablation_welsch_outer": "#cc79a7",
    "ablation_pca_reflect": "#56b4e9",
    "ablation_joint_bias": "#009e73",
    "selected": "#004c7f",
    "api": "#004c7f",
    "diagnostic": "#009e73",
    "coordinate": "#e69f00",
    "random": "#7f8c8d",
}

DISPLAY_NAMES = {
    "midterm_nls": "Midterm NLS",
    "capstone_nls": "Capstone NLS",
    "midterm_winner": "Midterm Winner (Huber+T)",
    "ablation_huber_outer": "Outer Huber+T",
    "ablation_welsch_outer": "Outer Welsch+T",
    "ablation_pca_reflect": "Huber+T+PCA-Reflect",
    "ablation_joint_bias": "Huber+T+PCA+Bias",
    "selected": "Capstone Selected",
}


def _setup_mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "axes.edgecolor": "#4a5568",
        "axes.linewidth": 0.8,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.5,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#cbd5e0",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "grid.color": "#e2e8f0",
        "grid.linewidth": 0.6,
    })
    return plt


def _style_axes(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.8)
    ax.set_axisbelow(True)


def plot_ecdf_id_ood(
    summary: dict[str, Any],
    experiments: dict[str, dict[str, Any]],
    out_path: Path,
) -> Path:
    """Fig 1: Dual-panel error ECDF on ID and OOD holdouts with CEP50/CEP90/30m lines."""
    plt = _setup_mpl()
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), dpi=220, sharey=True)
    panels = [
        ("holdout_id", "ID Holdout Error ECDF (n = 384)"),
        ("holdout_ood", "OOD Stress Holdout Error ECDF (n = 384)"),
    ]
    methods = [
        ("midterm_nls", ":", 1.4),
        ("midterm_winner", "--", 1.7),
        ("ablation_pca_reflect", "-.", 1.5),
        ("selected", "-", 2.3),
    ]
    for ax, (bucket, title) in zip(axes, panels):
        bucket_map = summary.get(bucket, {})
        for key, ls, lw in methods:
            exp = experiments.get(bucket_map.get(key, ""))
            if not exp:
                continue
            errs = np.sort(np.asarray(exp["trial_errors_m"], dtype=float))
            y = np.arange(1, errs.size + 1) / errs.size
            cep90 = float(exp["metrics"]["cep90_m"])
            ax.step(
                errs, y, where="post",
                label=f"{DISPLAY_NAMES.get(key, key)} (CEP90={cep90:.1f}m)",
                color=PALETTE.get(key, "#2c3e50"),
                linestyle=ls, linewidth=lw,
            )
        ax.axhline(0.90, color="#c0392b", linestyle=":", linewidth=0.9, alpha=0.8)
        ax.axhline(0.50, color="#718096", linestyle=":", linewidth=0.8, alpha=0.7)
        ax.axvline(30.0, color="#9b2c2c", linestyle="--", linewidth=0.9, alpha=0.75)
        ax.text(
            30.8, 0.36, "30m fail\nthreshold", fontsize=7.0, color="#9b2c2c",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.6),
        )
        ax.text(1.0, 0.915, "CEP90", fontsize=7.0, color="#c0392b")
        ax.set_xlim(0, 65)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Localization Error (m)")
        ax.set_title(title)
        _style_axes(ax)
        ax.legend(loc="lower right", framealpha=0.94)
    axes[0].set_ylabel("Empirical CDF")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_scenario_breakdown(
    summary: dict[str, Any],
    experiments: dict[str, dict[str, Any]],
    out_path: Path,
) -> Path:
    """Fig 2: Per-scenario CEP90 comparison across 6 ID and 6 OOD scenarios."""
    plt = _setup_mpl()
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8), dpi=220)
    methods = ["midterm_nls", "midterm_winner", "selected"]
    panels = [
        ("holdout_id", "ID Holdout: Per-Scenario CEP90 (m)"),
        ("holdout_ood", "OOD Holdout: Per-Scenario CEP90 (m)"),
    ]
    for ax, (bucket, title) in zip(axes, panels):
        bucket_map = summary.get(bucket, {})
        ref_exp = experiments.get(bucket_map.get("selected", "")) or experiments.get(bucket_map.get("midterm_nls", ""))
        if not ref_exp:
            continue
        scen_names = [s["name"] for s in ref_exp["scenarios"]]
        x = np.arange(len(scen_names))
        width = 0.25
        panel_max = 32.0
        for idx, mkey in enumerate(methods):
            exp = experiments.get(bucket_map.get(mkey, ""))
            if not exp:
                continue
            by_name = {sl["scenario_name"]: sl["cep90_m"] for sl in exp["slices"]}
            vals = [float(by_name.get(name, 0.0)) for name in scen_names]
            if vals:
                panel_max = max(panel_max, max(vals))
            bars = ax.bar(
                x + (idx - 1) * width, vals, width=width,
                label=DISPLAY_NAMES.get(mkey, mkey),
                color=PALETTE.get(mkey, "#333333"),
                edgecolor="white", linewidth=0.4,
            )
            if mkey == "selected":
                for bar, val in zip(bars, vals):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        val + panel_max * 0.015,
                        f"{val:.1f}",
                        ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#004c7f",
                    )
        ax.axhline(30.0, color="#9b2c2c", linestyle="--", linewidth=0.8, alpha=0.6)
        short_labels = [n.replace("ood_", "").replace("_", "\n") for n in scen_names]
        ax.set_xticks(x)
        ax.set_xticklabels(short_labels, fontsize=7.0)
        ax.set_ylim(0, panel_max * 1.32)
        ax.set_ylabel("CEP90 Error (m)")
        ax.set_title(title)
        _style_axes(ax)
        ax.legend(loc="upper left" if bucket == "holdout_id" else "upper right", framealpha=0.94)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_bootstrap_forest(summary: dict[str, Any], out_path: Path) -> Path:
    """Fig 3: Stratified paired bootstrap 95% CI forest plot (negative = improvement)."""
    plt = _setup_mpl()
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), dpi=220)
    rows_spec = [
        ("stratified_bootstrap_id", "selected_vs_midterm_nls", "ID: Selected - Midterm NLS"),
        ("stratified_bootstrap_id", "selected_vs_midterm_winner", "ID: Selected - Midterm Winner"),
        ("stratified_bootstrap_ood", "selected_vs_midterm_nls", "OOD: Selected - Midterm NLS"),
        ("stratified_bootstrap_ood", "selected_vs_midterm_winner", "OOD: Selected - Midterm Winner"),
    ]
    metric_panels = [
        ("cep90_m", "Stratified Paired Delta CEP90 (m)\n(Negative = Improvement)", 1.0, "m"),
        ("failure_rate_over_30m", "Stratified Paired Delta >30m Failure Rate (pp)\n(Negative = Improvement)", 100.0, "pp"),
    ]
    for ax, (metric, title, scale, unit) in zip(axes, metric_panels):
        labels, pts, lo_err, hi_err, cols = [], [], [], [], []
        for bucket_key, comp_key, label in rows_spec:
            comp = summary.get(bucket_key, {}).get(comp_key, {})
            stat = comp.get(metric)
            if not stat:
                continue
            pt = float(stat["point_estimate"]) * scale
            lo = float(stat["ci95"][0]) * scale
            hi = float(stat["ci95"][1]) * scale
            labels.append(label)
            pts.append(pt)
            lo_err.append(max(pt - lo, 0.0))
            hi_err.append(max(hi - pt, 0.0))
            cols.append("#004c7f" if hi < 0 else "#b7791f")
        y = np.arange(len(labels))
        ax.axvline(0.0, color="#c0392b", linestyle="--", linewidth=1.0)
        if labels:
            xmin = min(pts[i] - lo_err[i] for i in range(len(labels)))
            xmax = max(0.0, max(pts[i] + hi_err[i] for i in range(len(labels))))
            span = max(xmax - xmin, 1.0)
            ax.set_xlim(xmin - 0.22 * span, xmax + 0.14 * span)
            for idx in range(len(labels)):
                ax.errorbar(
                    pts[idx], y[idx],
                    xerr=[[lo_err[idx]], [hi_err[idx]]],
                    fmt="o", color=cols[idx], ecolor=cols[idx],
                    elinewidth=2.0, capsize=4, markersize=5.5,
                )
                label_txt = f"{pts[idx]:+.2f}{unit} [{pts[idx]-lo_err[idx]:+.2f}, {pts[idx]+hi_err[idx]:+.2f}]"
                hi_val = pts[idx] + hi_err[idx]
                if hi_val < 0.0 and pts[idx] > -0.28 * span:
                    # Right-align strictly left of the x=0 reference line so dashed line never crosses text
                    tx = -0.025 * span
                    ha = "right"
                else:
                    tx = pts[idx]
                    ha = "center"
                ax.text(
                    tx, y[idx] - 0.16,
                    label_txt,
                    ha=ha, va="bottom", fontsize=6.7, color=cols[idx],
                    bbox=dict(facecolor="white", alpha=0.82, edgecolor="none", pad=0.6),
                )
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=7.6)
        ax.set_ylim(-0.65, max(len(labels) - 0.35, 0.65))
        ax.invert_yaxis()
        ax.set_title(title)
        _style_axes(ax)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_conformal_uq(summary: dict[str, Any], out_path: Path) -> Path:
    """Fig 4: Empirical 90% coverage (Wilson CI) and per-scenario conformal radius adaptivity."""
    plt = _setup_mpl()
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), dpi=220)
    uq = summary.get("conformal_uq", {})
    id_u = uq.get("holdout_id_selected", {})
    ood_u = uq.get("holdout_ood_selected", {})

    # Panel A: Coverage comparison (ID vs OOD across Raw Fisher, Constant Conformal, Fisher-Normalized Conformal)
    ax = axes[0]
    uq_keys = [
        ("raw_fisher", "Raw Fisher\n(Uncalibrated)", "#a0aec0"),
        ("constant_conformal", "Constant\nSplit Conformal", "#e69f00"),
        ("normalized_conformal", "Fisher-Normalized\nSplit Conformal", "#004c7f"),
    ]
    x = np.arange(len(uq_keys))
    w = 0.34
    for s_idx, (split_label, data, hatch) in enumerate([("ID Holdout", id_u, ""), ("OOD Holdout", ood_u, "//")]):
        covs, lo_e, hi_e = [], [], []
        for k, _, _ in uq_keys:
            entry = data.get(k, {})
            c = float(entry.get("empirical_coverage", 0.0)) * 100.0
            ci = entry.get("coverage_wilson_ci95", [c / 100.0, c / 100.0])
            covs.append(c)
            lo_e.append(max(c - float(ci[0]) * 100.0, 0.0))
            hi_e.append(max(float(ci[1]) * 100.0 - c, 0.0))
        bars = ax.bar(
            x + (s_idx - 0.5) * w, covs, width=w,
            yerr=[lo_e, hi_e], capsize=3,
            label=split_label,
            color="#2b6cb0" if s_idx == 0 else "#d55e00",
            alpha=0.88 if s_idx == 0 else 0.78,
            hatch=hatch, edgecolor="white", linewidth=0.5,
        )
        for bar, val, hi_v in zip(bars, covs, hi_e):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + hi_v + 1.6,
                f"{val:.1f}%",
                ha="center", va="bottom", fontsize=6.7,
            )
    ax.axhline(90.0, color="#c0392b", linestyle="--", linewidth=1.1, label="Nominal 90%")
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label, _ in uq_keys], fontsize=7.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Empirical Coverage (%)")
    ax.set_title("90% Confidence Region Coverage (Wilson 95% CI)")
    _style_axes(ax)
    ax.legend(loc="lower right", framealpha=0.92)

    # Panel B: Per-scenario mean radius (Constant vs Fisher-Normalized on ID Holdout)
    ax2 = axes[1]
    by_scen_norm = id_u.get("normalized_conformal", {}).get("by_scenario", {})
    const_r = float(id_u.get("constant_conformal", {}).get("mean_radius_m", 0.0))
    if by_scen_norm:
        names = list(by_scen_norm.keys())
        radii = [float(by_scen_norm[n]["mean_radius_m"]) for n in names]
        covs = [float(by_scen_norm[n]["empirical_coverage"]) * 100.0 for n in names]
        xx = np.arange(len(names))
        bars = ax2.bar(xx, radii, width=0.55, color="#009e73", alpha=0.86, label="Fisher-Normalized Mean Radius")
        ax2.axhline(const_r, color="#e69f00", linestyle="--", linewidth=1.4, label=f"Constant Conformal ({const_r:.1f}m)")
        rmax = max(max(radii), const_r, 1.0)
        for bar, r_val, c_val in zip(bars, radii, covs):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                r_val + rmax * 0.025,
                f"{r_val:.1f}m\n({c_val:.0f}%)",
                ha="center", va="bottom", fontsize=6.5, color="#1a202c",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=0.6),
            )
        ax2.set_ylim(0, rmax * 1.42)
        ax2.set_xticks(xx)
        ax2.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=7.0)
    ax2.set_ylabel("Mean 90% Confidence Radius (m)")
    ax2.set_title("ID Per-Scenario Radius Adaptivity & Coverage")
    _style_axes(ax2)
    ax2.legend(loc="upper left", framealpha=0.92)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_equal_budget_convergence(
    benchmark_summary: dict[str, Any],
    out_path: Path,
) -> Path:
    """Fig 5: Equal-budget validation convergence curves + ID/OOD holdout bar comparison."""
    plt = _setup_mpl()
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6), dpi=220)
    policies = benchmark_summary.get("policies", {})
    budget = int(benchmark_summary.get("budget", 10))
    steps = np.arange(budget + 1)

    # Panel A: Validation best-so-far CEP90 curve
    ax = axes[0]
    rand = policies.get("random")
    if rand:
        med = np.asarray(rand["validation_curve_median"], dtype=float)
        q25 = np.asarray(rand["validation_curve_q25"], dtype=float)
        q75 = np.asarray(rand["validation_curve_q75"], dtype=float)
        ax.fill_between(steps[: len(med)], q25, q75, color=PALETTE["random"], alpha=0.22, label="Random (10 seeds IQR)")
        ax.plot(steps[: len(med)], med, color=PALETTE["random"], linestyle="--", linewidth=1.6, label="Random (median)")

    for key, label, ls, marker in [
        ("coordinate", "Coordinate Search", "-.", "s"),
        ("diagnostic", "Zero-Leakage Diagnostic", ":", "^"),
        ("api", "LangGraph LLM Agent (API)", "-", "o"),
    ]:
        entry = policies.get(key)
        if not entry:
            continue
        curve = np.asarray(entry["validation_curve_cep90"], dtype=float)
        ax.plot(
            steps[: len(curve)], curve,
            label=f"{label} ({curve[-1]:.2f}m)",
            color=PALETTE.get(key, "#2c3e50"),
            linestyle=ls, linewidth=2.0 if key == "api" else 1.6,
            marker=marker, markersize=4.0,
        )
    ax.set_xticks(steps)
    ax.set_xlabel("Candidate Evaluations (Budget)")
    ax.set_ylabel("Best Validation CEP90 (m)")
    ax.set_title("Equal-Budget Search Trajectory (Validation)")
    _style_axes(ax)
    ax.legend(loc="upper right", framealpha=0.92)

    # Panel B: Holdout ID vs OOD CEP90 comparison across all policies & midterm refs
    ax2 = axes[1]
    refs = benchmark_summary.get("references", {})
    entries: list[tuple[str, float, float]] = []
    if "midterm_nls" in refs:
        entries.append(("Midterm\nNLS", refs["midterm_nls"]["holdout_id_metrics"]["cep90_m"], refs["midterm_nls"]["holdout_ood_metrics"]["cep90_m"]))
    if "midterm_winner" in refs:
        entries.append(("Midterm\nWinner", refs["midterm_winner"]["holdout_id_metrics"]["cep90_m"], refs["midterm_winner"]["holdout_ood_metrics"]["cep90_m"]))
    if rand:
        entries.append(("Random\n(10s med)", rand["holdout_id_cep90_stats"]["median"], rand["holdout_ood_cep90_stats"]["median"]))
    for key, label in [("coordinate", "Coord."), ("diagnostic", "Diag."), ("api", "LLM\nAgent")]:
        if key in policies:
            entries.append((label, policies[key]["holdout_id_metrics"]["cep90_m"], policies[key]["holdout_ood_metrics"]["cep90_m"]))
    xx = np.arange(len(entries))
    w = 0.36
    id_vals = [e[1] for e in entries]
    ood_vals = [e[2] for e in entries]
    b1 = ax2.bar(xx - w / 2, id_vals, width=w, color="#004c7f", label="ID Holdout CEP90")
    b2 = ax2.bar(xx + w / 2, ood_vals, width=w, color="#d55e00", alpha=0.85, label="OOD Holdout CEP90")
    bmax = max(max(id_vals, default=1.0), max(ood_vals, default=1.0))
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2.0, h + bmax * 0.015, f"{h:.1f}", ha="center", va="bottom", fontsize=6.5)
    ax2.set_ylim(0, bmax * 1.22)
    ax2.set_xticks(xx)
    ax2.set_xticklabels([e[0] for e in entries], fontsize=7.2)
    ax2.set_ylabel("Holdout CEP90 (m)")
    ax2.set_title("Frozen Holdout Performance Across Policies")
    _style_axes(ax2)
    ax2.legend(loc="upper right", framealpha=0.92)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_capstone_figures(
    summary: dict[str, Any],
    experiments: dict[str, dict[str, Any]],
    out_dir: Path,
    *,
    benchmark_summary: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Render all capstone figures offline into out_dir and return a name->Path mapping."""
    out_dir.mkdir(parents=True, exist_ok=True)
    figures: dict[str, Path] = {}
    figures["ecdf"] = plot_ecdf_id_ood(summary, experiments, out_dir / "fig1_ecdf_id_ood.png")
    figures["scenarios"] = plot_scenario_breakdown(summary, experiments, out_dir / "fig2_scenario_breakdown.png")
    figures["bootstrap"] = plot_bootstrap_forest(summary, out_dir / "fig3_bootstrap_forest.png")
    figures["conformal_uq"] = plot_conformal_uq(summary, out_dir / "fig4_conformal_uq.png")
    if benchmark_summary is not None:
        figures["benchmark"] = plot_equal_budget_convergence(
            benchmark_summary, out_dir / "fig5_equal_budget_convergence.png"
        )
    return figures
