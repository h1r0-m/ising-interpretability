"""
Finite-size scaling for the 2D Ising model.

1. Fine scans: for each L, a 0.01-spaced temperature grid around the peaks of c and chi
   (located from your coarse scans in data/scan_L*.npz). Saved to data/fine_L{L}.npz,
   so the coarse files are never overwritten.
2. Peaks: a parabola fitted around the maximum of c(T) and chi(T) gives the peak height
   and position more precisely than the highest grid point; a bootstrap over the
   error bars gives their uncertainty.
3. Fits and figure (figures/finite_size_scaling.png):
     log chi_max  vs log L  -> slope gamma/nu       (exact 7/4)
     c_max        vs ln L   -> slope                (exact 0.4945, since alpha = 0)
     T*(L)        vs 1/L    -> intercept T_c        (exact 2.2692)

Run:  python fss.py           (runs any missing fine scans, then analyses)
"""

import os

import matplotlib.pyplot as plt
import numpy as np

from plots import INK, MUTED, SIZE_COLOURS, SIZE_MARKERS, TC, load_scans, style_axes
from scan import run_scan

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

SIZES = [8, 16, 32, 64]
STEP = 0.01            # fine temperature spacing
MARGIN = 0.08          # how far beyond the coarse peaks to scan
N_EQUIL = 10_000       # sweeps of burn-in per temperature (annealed)
N_MEASURE = 50_000     # measurement sweeps per temperature (near T_c, more is better)
OVERWRITE = False      # True re-runs fine scans that already exist

GAMMA_OVER_NU = 7 / 4
C_AMPLITUDE = (2 / np.pi) * np.log(1 + np.sqrt(2)) ** 2   # 0.4945..., exact log-divergence amplitude


# ---------------------------------------------------------------------------
# Fine scans
# ---------------------------------------------------------------------------

def fine_path(L, folder="data"):
    return os.path.join(folder, f"fine_L{L}.npz")


def fine_window(coarse):
    """Temperature grid covering the coarse peaks of both c and chi, plus a margin."""
    T_c_peak = coarse["T"][np.argmax(coarse["c"])]
    T_chi_peak = coarse["T"][np.argmax(coarse["chi"])]
    lo = min(T_c_peak, T_chi_peak) - MARGIN
    hi = max(T_c_peak, T_chi_peak) + MARGIN
    return np.round(np.arange(lo, hi + STEP / 2, STEP), 4)


def run_fine_scans(coarse_scans):
    for coarse in coarse_scans:
        L = int(coarse["L"])
        if L not in SIZES:
            continue
        path = fine_path(L)
        if os.path.exists(path) and not OVERWRITE:
            print(f"L={L}: {path} exists, skipping (set OVERWRITE = True to re-run)")
            continue
        Ts = fine_window(coarse)
        print(f"L={L}: fine scan T = {Ts[0]:.2f} ... {Ts[-1]:.2f} ({len(Ts)} temperatures)")
        result = run_scan(L, Ts, n_equil=N_EQUIL, n_measure=N_MEASURE, anneal=True, seed=L)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, **result)
        print(f"saved {path}")


def load_fine():
    scans = []
    for L in SIZES:
        path = fine_path(L)
        if os.path.exists(path):
            with np.load(path) as d:
                scans.append({k: d[k] for k in d.files})
    return scans


# ---------------------------------------------------------------------------
# Peaks
# ---------------------------------------------------------------------------

def parabola_peak(T, y, frac=0.7, min_points=5):
    """
    Vertex of a parabola fitted to the points around the maximum of y(T).
    Uses the contiguous points with y >= frac * max (at least min_points), so the
    fit window adapts to how wide the peak is.
    """
    i = int(np.argmax(y))
    lo, hi = i, i + 1
    while lo > 0 and y[lo - 1] >= frac * y[i]:
        lo -= 1
    while hi < len(y) and y[hi] >= frac * y[i]:
        hi += 1
    while hi - lo < min_points and (lo > 0 or hi < len(y)):
        lo, hi = max(0, lo - 1), min(len(y), hi + 1)
    a, b, c = np.polyfit(T[lo:hi], y[lo:hi], 2)
    T_peak = -b / (2 * a) if a < 0 else T[i]
    if not (T[lo] <= T_peak <= T[hi - 1]):   # vertex outside the window: fall back to the highest point
        return T[i], y[i]
    return T_peak, a * T_peak ** 2 + b * T_peak + c


def peak_with_error(T, y, yerr, n_boot=500, seed=0):
    """Parabola peak, with uncertainties from re-fitting noisy copies of the data (16-84% range)."""
    rng = np.random.default_rng(seed)
    T_peak, y_peak = parabola_peak(T, y)
    samples = np.array([parabola_peak(T, y + rng.normal(0, yerr)) for _ in range(n_boot)])
    lo, hi = np.percentile(samples, [16, 84], axis=0)
    return T_peak, (hi[0] - lo[0]) / 2, y_peak, (hi[1] - lo[1]) / 2


def all_peaks(fine_scans):
    rows = []
    for s in fine_scans:
        row = {"L": int(s["L"])}
        for key in ["c", "chi"]:
            Tp, Tp_err, yp, yp_err = peak_with_error(s["T"], s[key], s[key + "_err"])
            row.update({f"{key}_T": Tp, f"{key}_T_err": Tp_err, f"{key}_max": yp, f"{key}_max_err": yp_err})
        rows.append(row)
    return rows


def linear_fit(x, y, yerr):
    """Weighted straight-line fit. Returns slope, slope_err, intercept, intercept_err."""
    w = 1 / np.maximum(yerr, 1e-12)
    coeffs, cov = np.polyfit(x, y, 1, w=w, cov="unscaled")
    return coeffs[0], np.sqrt(cov[0, 0]), coeffs[1], np.sqrt(cov[1, 1])


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def plot_fss(peaks, save_path="figures/finite_size_scaling.png"):
    L = np.array([p["L"] for p in peaks], dtype=float)
    chi = np.array([p["chi_max"] for p in peaks])
    chi_err = np.array([p["chi_max_err"] for p in peaks])
    c = np.array([p["c_max"] for p in peaks])
    c_err = np.array([p["c_max_err"] for p in peaks])
    Tchi = np.array([p["chi_T"] for p in peaks])
    Tchi_err = np.array([p["chi_T_err"] for p in peaks])
    Tc_ = np.array([p["c_T"] for p in peaks])
    Tc_err = np.array([p["c_T_err"] for p in peaks])

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    colours = [SIZE_COLOURS[i % 4] for i in range(len(L))]
    markers = [SIZE_MARKERS[i % 4] for i in range(len(L))]
    results = {}

    # (a) susceptibility peak: log-log, slope gamma/nu
    ax = axes[0]
    x, y = np.log(L), np.log(chi)
    yerr = chi_err / chi
    slope, slope_err, icpt, _ = linear_fit(x, y, yerr)
    results["gamma/nu"] = (slope, slope_err)
    xs = np.linspace(x.min() - 0.15, x.max() + 0.15, 50)
    ax.plot(xs, icpt + slope * xs, color=INK, linewidth=1.5, zorder=2,
            label=rf"fit: slope $= {slope:.3f} \pm {slope_err:.3f}$")
    for xi, yi, ei, col, mk, Li in zip(x, y, yerr, colours, markers, L):
        ax.errorbar(xi, yi, yerr=ei, fmt=mk, color=col, markersize=8, capsize=3, zorder=3, label=f"L = {int(Li)}")
    style_axes(ax, r"$\ln \chi_{\max}$")
    ax.set_xlabel(r"$\ln L$", color=INK)
    ax.set_title(rf"$\chi_{{\max}} \propto L^{{\gamma/\nu}}$, exact $\gamma/\nu = 7/4$", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=9)

    # (b) heat-capacity peak: linear in ln L
    ax = axes[1]
    x = np.log(L)
    slope_c, slope_c_err, icpt_c, _ = linear_fit(x, c, c_err)
    results["c amplitude"] = (slope_c, slope_c_err)
    ax.plot(xs, icpt_c + slope_c * xs, color=INK, linewidth=1.5, zorder=2,
            label=rf"fit: slope $= {slope_c:.3f} \pm {slope_c_err:.3f}$")
    for xi, yi, ei, col, mk, Li in zip(x, c, c_err, colours, markers, L):
        ax.errorbar(xi, yi, yerr=ei, fmt=mk, color=col, markersize=8, capsize=3, zorder=3, label=f"L = {int(Li)}")
    style_axes(ax, r"$c_{\max}$")
    ax.set_xlabel(r"$\ln L$", color=INK)
    ax.set_title(rf"$c_{{\max}} \approx a\,\ln L + b$, exact $a = {C_AMPLITUDE:.4f}$", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=9)

    # (c) peak positions vs 1/L: extrapolate to T_c
    ax = axes[2]
    x = 1 / L
    xs_inv = np.linspace(0, x.max() * 1.1, 50)
    for T_peaks, T_errs, name, label, style in [(Tchi, Tchi_err, "chi peak", r"$\chi$ peak", "-"), (Tc_, Tc_err, "c peak", r"$c$ peak", ":")]:
        s, s_err, icpt_T, icpt_T_err = linear_fit(x, T_peaks, T_errs)
        results[f"T_c from {name}"] = (icpt_T, icpt_T_err)
        ax.plot(xs_inv, icpt_T + s * xs_inv, color=INK, linestyle=style, linewidth=1.5, zorder=2,
                label=rf"{label}: $T_c = {icpt_T:.3f} \pm {icpt_T_err:.3f}$")
        for xi, yi, ei, col, mk in zip(x, T_peaks, T_errs, colours, markers):
            ax.errorbar(xi, yi, yerr=ei, fmt=mk, color=col, markersize=8, capsize=3, zorder=3,
                        markerfacecolor=col if style == "-" else "white")
    ax.axhline(TC, color=MUTED, linestyle="--", linewidth=1.5, zorder=1, label=rf"exact $T_c = {TC:.4f}$")
    style_axes(ax, r"peak temperature $T^*(L)$")
    ax.set_xlabel(r"$1/L$", color=INK)
    ax.set_xlim(left=0)
    ax.set_title(r"$T^*(L) - T_c \propto L^{-1/\nu} = 1/L$  (filled: $\chi$, open: $c$)", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=9)

    fig.suptitle("Finite-size scaling of the 2D Ising model", color=INK, fontsize=13)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=160)
    print(f"saved {save_path}")
    return fig, results


def report(peaks, results):
    print("\nPeaks (parabola fit, bootstrap errors):")
    print(f"{'L':>4} {'T*(chi)':>16} {'chi_max':>16} {'T*(c)':>16} {'c_max':>16}")
    for p in peaks:
        print(f"{p['L']:>4} "
              f"{p['chi_T']:>9.4f} ± {p['chi_T_err']:.4f} {p['chi_max']:>9.3f} ± {p['chi_max_err']:.3f} "
              f"{p['c_T']:>9.4f} ± {p['c_T_err']:.4f} {p['c_max']:>9.4f} ± {p['c_max_err']:.4f}")
    print("\nFits vs exact:")
    g, ge = results["gamma/nu"]
    print(f"  gamma/nu          = {g:.3f} ± {ge:.3f}   (exact 1.750)")
    a, ae = results["c amplitude"]
    print(f"  c_max ln-L slope  = {a:.3f} ± {ae:.3f}   (exact {C_AMPLITUDE:.4f})")
    for k, (v, e) in results.items():
        if k.startswith("T_c"):
            print(f"  {k:<17} = {v:.4f} ± {e:.4f}  (exact {TC:.4f})")


if __name__ == "__main__":
    coarse = load_scans()
    if not coarse:
        raise SystemExit("No coarse scans in data/. Run  python scan.py  first.")
    run_fine_scans(coarse)
    fine = load_fine()
    if len(fine) < 3:
        raise SystemExit("Need fine scans for at least 3 sizes.")
    peaks = all_peaks(fine)
    _, results = plot_fss(peaks)
    report(peaks, results)
    plt.show()
