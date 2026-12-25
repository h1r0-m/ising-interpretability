"""
Plotting for the Ising scans: points with error bars, exact results, T_c line,
several lattice sizes overlaid. Reads data/scan_L*.npz written by scan.py.

Run:  python plots.py        (after python scan.py)
"""

import glob
import os

import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Exact results
# ---------------------------------------------------------------------------

TC = 2 / np.log(1 + np.sqrt(2))  # 2.269185...


def yang_m(T):
    """Exact spontaneous magnetisation of the infinite 2D Ising model (Yang 1952)."""
    T = np.asarray(T, dtype=float)
    inside = np.clip(1 - np.sinh(2 / T) ** (-4), 0, None)
    return np.where(T < TC, inside ** (1 / 8), 0.0)


# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------

# One pink hue, light -> dark as L grows (L is ordered, so a sequential ramp).
SIZE_COLOURS = ["#F472B6", "#DB2777", "#9D174D", "#500724"]
SIZE_MARKERS = ["o", "s", "^", "D"]
INK = "#1F2937"        # text and the exact curve
MUTED = "#9CA3AF"      # T_c line
GRID = "#E5E7EB"

LABELS = {
    "e": r"energy per spin  $\langle e \rangle$",
    "m": r"magnetisation  $\langle |m| \rangle$",
    "c": r"heat capacity per spin  $c$",
    "chi": r"susceptibility per spin  $\chi$",
}


def style_axes(ax, ylabel):
    ax.set_xlabel(r"temperature  $T$  ($J/k_B$)", color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK)


def add_tc_line(ax, label=True):
    ax.axvline(TC, color=MUTED, linestyle="--", linewidth=1.5, zorder=1,
               label=rf"$T_c \approx {TC:.3f}$" if label else None)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_scans(folder="data"):
    """All saved scans, sorted by lattice size."""
    scans = []
    for path in glob.glob(os.path.join(folder, "scan_L*.npz")):
        with np.load(path) as d:
            scans.append({k: d[k] for k in d.files})
    return sorted(scans, key=lambda s: int(s["L"]))


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_observable(ax, scans, key, exact=None):
    """One observable vs T, every lattice size overlaid, with error bars."""
    for i, s in enumerate(scans):
        ax.errorbar(
            s["T"], s[key], yerr=s[key + "_err"],
            fmt=SIZE_MARKERS[i % 4], markersize=6, linestyle="none",
            color=SIZE_COLOURS[i % 4], ecolor=SIZE_COLOURS[i % 4],
            elinewidth=1.2, capsize=2.5,
            label=f"L = {int(s['L'])}", zorder=3,
        )
    if exact is not None:
        T_fine = np.linspace(min(s["T"].min() for s in scans), max(s["T"].max() for s in scans), 600)
        ax.plot(T_fine, exact(T_fine), color=INK, linewidth=2, zorder=2, label="exact (infinite lattice)")
    add_tc_line(ax)
    style_axes(ax, LABELS[key])
    ax.legend(frameon=False, fontsize=9)


def plot_all(scans, save_path="figures/observables.png"):
    """2x2 panel: e, |m|, c, chi. Saved for the README."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)
    plot_observable(axes[0, 0], scans, "e")
    plot_observable(axes[0, 1], scans, "m", exact=yang_m)
    plot_observable(axes[1, 0], scans, "c")
    plot_observable(axes[1, 1], scans, "chi")
    sizes = ", ".join(str(int(s["L"])) for s in scans)
    fig.suptitle(f"2D Ising model, Metropolis Monte Carlo (L = {sizes})", color=INK, fontsize=13)
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=160)
        print(f"saved {save_path}")
    return fig


def plot_single(scans, key, save_path=None):
    """One observable on its own, larger."""
    fig, ax = plt.subplots(figsize=(8, 5.5), constrained_layout=True)
    plot_observable(ax, scans, key, exact=yang_m if key == "m" else None)
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=160)
        print(f"saved {save_path}")
    return fig


def plot_equilibration(runs, T, L, save_path=None):
    """
    e and |m| against sweep number, for several runs at the same T
    (e.g. a cold start and a hot start).

    runs: dict  label -> (e_series, m_series), one value per sweep.
    """
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
    for i, (label, (e_series, m_series)) in enumerate(runs.items()):
        colour = SIZE_COLOURS[(2 * i) % 4]
        axes[0].plot(e_series, color=colour, linewidth=1.2, label=label)
        axes[1].plot(np.abs(m_series), color=colour, linewidth=1.2, label=label)
    style_axes(axes[0], r"$e$")
    style_axes(axes[1], r"$|m|$")
    axes[0].set_xlabel("")
    axes[1].set_xlabel("sweeps", color=INK)
    axes[0].legend(frameon=False)
    fig.suptitle(f"Equilibration at T = {T}, L = {L}", color=INK)
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=160)
    return fig


if __name__ == "__main__":
    scans = load_scans()
    if not scans:
        raise SystemExit("No data/scan_L*.npz found. Run  python scan.py  first.")
    plot_all(scans)
    plt.show()
