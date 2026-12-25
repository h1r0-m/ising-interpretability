"""
Temperature scans: run the simulation, record time series, and save averages with error bars.

Uses only the public parts of your Lattice class (sweep, E, M, lattice, N, T),
so main.py stays yours. Results go to data/scan_L{L}.npz, so you can re-plot
without re-running the simulation (see plots.py).

Run:  python scan.py
"""

import os
import time

import numpy as np

from main import Lattice


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def blocks(x, n_blocks):
    """Split a 1D series into n_blocks consecutive, equal-length blocks (drops the remainder)."""
    x = np.asarray(x, dtype=float)
    size = len(x) // n_blocks
    return x[: size * n_blocks].reshape(n_blocks, size)


def mean_and_error(x, n_blocks=10):
    """Mean of a correlated series, with a blocking error bar."""
    block_means = blocks(x, n_blocks).mean(axis=1)
    return np.mean(x), block_means.std(ddof=1) / np.sqrt(n_blocks)


def fluctuation_and_error(x, prefactor, n_blocks=10, use_abs=False):
    """
    prefactor * (<x^2> - <x>^2), computed separately in each block.
    Returns the full-run value and the blocking error bar.
    use_abs=True uses <|x|>^2 for the second term (for the susceptibility).
    """
    x = np.asarray(x, dtype=float)

    def var(y):
        second = np.mean(np.abs(y)) ** 2 if use_abs else np.mean(y) ** 2
        return prefactor * (np.mean(y ** 2) - second)

    per_block = np.array([var(b) for b in blocks(x, n_blocks)])
    return var(x), per_block.std(ddof=1) / np.sqrt(n_blocks)


# ---------------------------------------------------------------------------
# One temperature
# ---------------------------------------------------------------------------

def measure(lat, n_measure, every=1):
    """Run n_measure measurements, `every` sweeps apart. Returns arrays of total E and M."""
    E_series = np.empty(n_measure)
    M_series = np.empty(n_measure)
    for k in range(n_measure):
        lat.sweep(every)
        E_series[k] = lat.E()
        M_series[k] = lat.M()
    return E_series, M_series


def summarise(E_series, M_series, N, T, n_blocks=10):
    """Turn time series into the four observables, each with an error bar."""
    e, e_err = mean_and_error(E_series / N, n_blocks)
    m, m_err = mean_and_error(np.abs(M_series) / N, n_blocks)
    c, c_err = fluctuation_and_error(E_series, 1 / (N * T ** 2), n_blocks)
    chi, chi_err = fluctuation_and_error(M_series, 1 / (N * T), n_blocks, use_abs=True)
    return dict(e=e, e_err=e_err, m=m, m_err=m_err, c=c, c_err=c_err, chi=chi, chi_err=chi_err)


# ---------------------------------------------------------------------------
# A full scan
# ---------------------------------------------------------------------------

def run_scan(L, T_values, n_equil, n_measure, every=1, anneal=True, n_blocks=10, seed=None):
    """
    Scan temperatures in increasing order.

    anneal=True: each temperature starts from the previous temperature's final
    configuration (the first starts all-up), so burn-in can be shorter.
    """
    if seed is not None:
        np.random.seed(seed)
        import random
        random.seed(seed)

    T_values = np.sort(np.asarray(T_values, dtype=float))
    keys = ["e", "e_err", "m", "m_err", "c", "c_err", "chi", "chi_err"]
    out = {k: [] for k in keys}

    previous = None
    t0 = time.time()
    for i, T in enumerate(T_values):
        lat = Lattice(L, T)
        if anneal and previous is not None:
            lat.lattice = previous.copy()

        lat.sweep(n_equil)
        E_series, M_series = measure(lat, n_measure, every)
        stats = summarise(E_series, M_series, lat.N, T, n_blocks)
        for k in keys:
            out[k].append(stats[k])
        previous = lat.lattice

        elapsed = time.time() - t0
        remaining = elapsed / (i + 1) * (len(T_values) - i - 1)
        print(f"L={L:3d}  T={T:.3f}  |m|={stats['m']:.3f}  c={stats['c']:.3f}  "
              f"chi={stats['chi']:.3f}   ({elapsed:5.0f}s elapsed, ~{remaining:4.0f}s left)")

    result = {k: np.array(v) for k, v in out.items()}
    result.update(T=T_values, L=L, n_equil=n_equil, n_measure=n_measure, every=every)
    return result


def save_scan(result, folder="data"):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"scan_L{result['L']}.npz")
    np.savez(path, **result)
    print(f"saved {path}")
    return path


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Coarse grid away from T_c, fine grid near it.
    T_values = np.concatenate([
        np.arange(1.5, 2.0, 0.1),
        np.arange(2.0, 2.6, 0.05),
        np.arange(2.6, 3.51, 0.1),
    ])

    for L in [8, 16]:          # add 32 once the chessboard update makes sweeps faster
        result = run_scan(
            L,
            T_values,
            n_equil=1000,      # per temperature (annealing keeps this modest)
            n_measure=2000,    # measurements per temperature
            every=1,           # sweeps between measurements
            anneal=True,
            seed=0,
        )
        save_scan(result)
