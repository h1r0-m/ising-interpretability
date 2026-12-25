import matplotlib.pyplot as plt
from main import Lattice

if __name__ == "__main__":
    # parameters
    L = 16
    T = 2.269
    n_sweeps = 3000

    l = Lattice(L, T)
    e_array = [l.e()]
    m_array = [abs(l.m())]
    for i in range(n_sweeps):
        l.sweep()
        e_array.append(l.e())
        m_array.append(l.m())

    plt.figure(figsize = (10,6))
    plt.plot(range(0, n_sweeps + 1), e_array)
    plt.xlabel("# of sweeps")
    plt.ylabel("e")

    plt.figure(figsize = (10,6))
    plt.plot(range(0, n_sweeps + 1), m_array)
    plt.xlabel("# of sweeps")
    plt.ylabel("abs(m)")

    plt.show()