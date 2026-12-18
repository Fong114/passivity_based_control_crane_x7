#!/usr/bin/env python3
"""Generate publication-style figures from Adaptive Energy-Based Control CSV."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
            "mathtext.fontset": "stix",
            "font.size": 10.5,
            "axes.labelsize": 11.5,
            "axes.linewidth": 1.1,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "xtick.major.size": 4.0,
            "ytick.major.size": 4.0,
            "legend.frameon": True,
            "legend.edgecolor": "black",
            "legend.facecolor": "white",
            "legend.framealpha": 0.96,
            "legend.fontsize": 9.2,
            "grid.linestyle": "--",
            "grid.alpha": 0.55,
            "grid.color": "#8c8c8c",
        }
    )


def add_panel_label(ax: plt.Axes, text: str, x: float = 0.02, y: float = 0.88) -> None:
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        fontsize=10.5,
        fontweight="bold",
        va="top",
        ha="left",
        bbox=dict(
            boxstyle="round,pad=0.22",
            facecolor="white",
            edgecolor="black",
            linewidth=1.0,
        ),
        zorder=6,
    )


def draw_tank_and_k(
    ax_tank: plt.Axes, ax_k: plt.Axes, df: pd.DataFrame
) -> None:
    t = df["time"]
    t_max = float(t.iloc[-1])

    ax_tank.plot(t, df["E2"], color="blue", lw=1.7, label=r"$E_2$")
    ax_tank.axhline(1.0, color="black", ls="--", lw=1.2, label=r"$E_{2,\mathrm{lower}}$")
    ax_tank.axhline(3.0, color="black", ls="-.", lw=1.2, label=r"$E_{2,\mathrm{upper}}$")
    ax_tank.axhline(1.5, color="red", ls="--", lw=1.2, label=r"$E_{2,\mathrm{lower}}+\varepsilon_2$")
    ax_tank.axhline(2.5, color="red", ls="-.", lw=1.2, label=r"$E_{2,\mathrm{upper}}-\varepsilon_1$")
    ax_tank.set_xlim(0.0, t_max)
    ax_tank.set_ylim(0.4, 3.18)
    ax_tank.set_ylabel("Energy (J)")
    ax_tank.grid(True)
    add_panel_label(ax_tank, "(a) Virtual Energy Tank", x=0.02, y=0.86)
    ax_tank.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        columnspacing=1.0,
        handlelength=1.8,
        borderpad=0.35,
    )

    ax_k.plot(t, df["K1"], color="blue", lw=1.6, label=r"$\hat{K}_1$")
    ax_k.plot(t, df["K2"], color="green", lw=1.6, ls="--", label=r"$\hat{K}_2$")
    ax_k.axhline(0.1, color="black", ls="--", lw=1.2, label=r"$\hat{K}^{\min}$")
    ax_k.axhline(20.0, color="black", ls="-.", lw=1.2, label=r"$\hat{K}^{\max}$")
    ax_k.set_xlim(0.0, t_max)
    ax_k.set_ylim(-0.8, 21.5)
    ax_k.set_ylabel(r"$\hat{K}$")
    ax_k.set_xlabel("Time (s)")
    ax_k.grid(True)
    add_panel_label(ax_k, r"(b) Adaptive Gain $\hat{K}$", x=0.02, y=0.88)
    ax_k.legend(loc="upper right", ncol=2, handlelength=1.8)


def draw_power_flow(
    ax_p1: plt.Axes, ax_p2: plt.Axes, df: pd.DataFrame
) -> None:
    t = df["time"]
    t_max = float(t.iloc[-1])

    p1_act = df["psi1"] * df["p1"]
    p2_act = df["psi2"] * df["p2"]

    ax_p1.plot(t, p1_act, color="blue", lw=1.35, label=r"$p_1$")
    ax_p1.plot(t, df["p_bar1"], color="red", lw=1.45, label=r"$\hat{\bar{p}}_1$")
    ax_p1.axhline(0.60, color="black", ls="-.", lw=1.2, label=r"$\hat{\bar{p}}_1^{\max}$")
    ax_p1.set_xlim(0.0, t_max)
    p1_min = min(-0.35, float(p1_act.min()) * 1.12)
    ax_p1.set_ylim(p1_min, 0.95)
    ax_p1.set_ylabel("Power Flow (W)")
    ax_p1.grid(True)
    add_panel_label(ax_p1, "(a) Joint 1", x=0.02, y=0.22)
    ax_p1.legend(loc="lower right", ncol=3, handlelength=1.4, columnspacing=0.7)

    ax_p2.plot(t, p2_act, color="blue", lw=1.35, label=r"$p_2$")
    ax_p2.plot(t, df["p_bar2"], color="red", lw=1.45, label=r"$\hat{\bar{p}}_2$")
    ax_p2.axhline(0.40, color="black", ls="-.", lw=1.2, label=r"$\hat{\bar{p}}_2^{\max}$")
    ax_p2.set_xlim(0.0, t_max)
    p2_min = min(-0.35, float(p2_act.min()) * 1.12)
    ax_p2.set_ylim(p2_min, 0.65)
    ax_p2.set_ylabel("Power Flow (W)")
    ax_p2.set_xlabel("Time (s)")
    ax_p2.grid(True)
    add_panel_label(ax_p2, "(b) Joint 2", x=0.02, y=0.22)
    ax_p2.legend(loc="lower right", ncol=3, handlelength=1.4, columnspacing=0.7)


def draw_tracking_gains(
    ax_k: plt.Axes, ax_err: plt.Axes, df: pd.DataFrame
) -> None:
    t = df["time"]
    t_max = float(t.iloc[-1])
    pos_err_mm = np.hypot(df["x_des"] - df["x_act"], df["y_des"] - df["y_act"]) * 1000.0
    f_ext_norm = np.hypot(df["fx_ext"], df["fy_ext"])

    ax_k.plot(t, df["kappa1"], color="red", lw=1.6, label=r"$\hat{\kappa}_1$")
    ax_k.plot(t, df["kappa2"], color="blue", lw=1.6, label=r"$\hat{\kappa}_2$")
    ax_k.axhline(0.2, color="black", ls="--", lw=1.2, label=r"$\hat{\kappa}^{\min}$")
    ax_k.axhline(3.0, color="black", ls="-.", lw=1.2, label=r"$\hat{\kappa}^{\max}$")
    ax_k.set_xlim(0.0, t_max)
    ax_k.set_ylim(0.0, 3.35)
    ax_k.set_ylabel(r"$\hat{\kappa}$")
    ax_k.grid(True)
    add_panel_label(ax_k, "(a) Joints 1 & 2", x=0.02, y=0.90)
    ax_k.legend(loc="upper right", ncol=4, handlelength=1.4, columnspacing=0.75)

    ax_err.plot(t, pos_err_mm, color="blue", lw=1.5, label="Error")
    ax_err.set_xlim(0.0, t_max)
    ax_err.set_ylim(0.0, max(155.0, float(pos_err_mm.max()) * 1.32))
    ax_err.set_ylabel("Error (mm)")
    ax_err.set_xlabel("Time (s)")
    ax_err.grid(True)
    add_panel_label(ax_err, "(b) Tracking Error", x=0.02, y=0.92)

    ax_f = ax_err.twinx()
    ax_f.fill_between(t, 0.0, f_ext_norm, color="red", alpha=0.18, label=r"$\|F_{\mathrm{ext}}\|$")
    ax_f.plot(t, f_ext_norm, color="red", lw=1.0, ls="--", alpha=0.75)
    ax_f.set_ylim(0.0, 6.8)
    ax_f.set_ylabel(r"$\|F_{\mathrm{ext}}\|$ (N)", color="#b00000")
    ax_f.tick_params(axis="y", colors="#b00000", direction="in")

    h1, l1 = ax_err.get_legend_handles_labels()
    h2, l2 = ax_f.get_legend_handles_labels()
    ax_err.legend(h1 + h2, l1 + l2, loc="upper right", ncol=2, handlelength=1.4, columnspacing=0.7)


def plot_results(csv_path: Path, out_dir: Path) -> None:
    configure_style()
    df = pd.read_csv(csv_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Virtual Energy Tank and Adaptive Gain K
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.2, 5.4), sharex=True)
    draw_tank_and_k(ax1, ax2, df)
    fig.tight_layout(h_pad=0.6)
    fig.savefig(out_dir / "tank_energy_and_K.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # 2. Power Flow in Joints 1 & 2
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.2, 5.4), sharex=True)
    draw_power_flow(ax1, ax2, df)
    fig.tight_layout(h_pad=0.6)
    fig.savefig(out_dir / "power_flow.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # 3. Tracking Control Gains & Error
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.4, 5.4), sharex=True)
    draw_tracking_gains(ax1, ax2, df)
    fig.tight_layout(h_pad=0.6)
    fig.savefig(out_dir / "tracking_control_gains.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # 4. Slide-style 1x3 Overview Banner
    fig = plt.figure(figsize=(16.5, 5.3))
    gs = fig.add_gridspec(2, 3, wspace=0.28, hspace=0.14)
    ax_t0 = fig.add_subplot(gs[0, 0])
    ax_t1 = fig.add_subplot(gs[1, 0], sharex=ax_t0)
    ax_p0 = fig.add_subplot(gs[0, 1])
    ax_p1 = fig.add_subplot(gs[1, 1], sharex=ax_p0)
    ax_k0 = fig.add_subplot(gs[0, 2])
    ax_k1 = fig.add_subplot(gs[1, 2], sharex=ax_k0)

    draw_tank_and_k(ax_t0, ax_t1, df)
    draw_power_flow(ax_p0, ax_p1, df)
    draw_tracking_gains(ax_k0, ax_k1, df)

    for ax in (ax_t0, ax_p0, ax_k0):
        plt.setp(ax.get_xticklabels(), visible=False)

    ax_t1.set_title("Tank Energy and Energy Compensation Gains", y=-0.38, fontsize=11.5, fontweight="bold")
    ax_p1.set_title("Power Flow in Active Joints", y=-0.38, fontsize=11.5, fontweight="bold")
    ax_k1.set_title("Tracking Control Gains and Response", y=-0.38, fontsize=11.5, fontweight="bold")

    fig.savefig(
        out_dir / "adaptive_energy_results_overview.png",
        dpi=240,
        bbox_inches="tight",
    )
    plt.close(fig)

    # 5. Planar XY Trajectory
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    ax.plot(df["x_des"], df["y_des"], "k--", lw=1.6, label="Reference")
    ax.plot(df["x_act"], df["y_act"], color="blue", lw=1.7, label="Actual EE")
    ax.scatter(
        [df["x_act"].iloc[0]],
        [df["y_act"].iloc[0]],
        c="red",
        s=55,
        zorder=5,
        label="Start",
    )
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title("Planar Oxy End-Effector Trajectory", fontsize=11.5, fontweight="bold")
    ax.legend(loc="best")
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(
        out_dir / "adaptive_energy_trajectory_xy.png", dpi=240, bbox_inches="tight"
    )
    plt.close(fig)

    pos_err_mm = np.hypot(df["x_des"] - df["x_act"], df["y_des"] - df["y_act"]) * 1000.0
    rmse_mm = float(np.sqrt(np.mean(pos_err_mm**2)))
    print(f"[OK] Saved publication figures to {out_dir}")
    print(
        f"     Tracking RMSE: {rmse_mm:.2f} mm | Max error: {pos_err_mm.max():.2f} mm | "
        f"Tank E2: [{df['E2'].min():.3f}, {df['E2'].max():.3f}] J"
    )


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Plot Adaptive Energy-Based Control results."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=root / "results" / "mujoco_adaptive_energy.csv",
    )
    parser.add_argument("--out", type=Path, default=root / "results")
    args = parser.parse_args()
    plot_results(args.csv, args.out)


if __name__ == "__main__":
    main()
