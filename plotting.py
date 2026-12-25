import matplotlib.pyplot as plt
from main import Lattice
import numpy as np
import math

if __name__ == "__main__":
    # parameters
    L = 16
    T_array = np.arange(1.5, 3.5, 0.1)
    n_sweeps = 3000
    m_array = []
    e_array = []
    c_array = []
    chi_array = []

    for T in T_array:
        print(f"T = {T}")
        l = Lattice(L, T)
        l.sweep(n_sweeps)
        m_array.append(abs(l.m()))
        e_array.append(l.e())
        c, chi = l.res(1000)
        c_array.append(c)
        chi_array.append(chi)

    Tc = 2 / np.log(1 + np.sqrt(2))  # ~2.269185

    plt.figure(figsize = (10,6))
    plt.plot(T_array, e_array)
    plt.axvline(x = Tc)
    plt.xlabel("T")
    plt.ylabel("e")

    T_plot = np.linspace(1.5, 3.5, 500)

    inside = 1 - np.sinh(2 / T_plot) ** (-4)
    m_plot = np.where(T_plot < Tc, np.maximum(inside, 0) ** (1 / 8), 0.0)

    plt.figure(figsize=(10, 6))
    plt.plot(T_array, m_array, "o", label="Metropolis")
    plt.plot(T_plot, m_plot, label="Exact (Onsager–Yang)")
    plt.axvline(x=Tc, color="red", linestyle="--", label=f"$T_c \\approx {Tc:.3f}$")
    plt.xlabel("T")
    plt.ylabel("abs(m)")
    plt.legend()

    plt.figure(figsize = (10,6))
    plt.plot(T_array, c_array)
    plt.axvline(x = Tc)
    plt.xlabel("T")
    plt.ylabel("c")

    plt.figure(figsize = (10,6))
    plt.plot(T_array, chi_array)
    plt.axvline(x = Tc)
    plt.xlabel("T")
    plt.ylabel("chi")
    
    plt.show()