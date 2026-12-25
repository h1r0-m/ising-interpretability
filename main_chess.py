import numpy as np
import random
import math
import matplotlib.pyplot as plt
import statistics

class Lattice:
    def __init__(self, L, T):
        self.L = L
        self.N = L ** 2
        self.T = T
        self.lattice = np.ones((L,L))
        i,j = np.indices((self.L, self.L))
        self.white = (i+j) % 2 == 0
        self.black = (i+j) % 2 == 1

    def nb(self, point):
        nb = []
        for i in [-1,1]:
            nb.append([(point[0] + i) % self.L, point[1]])
            nb.append([point[0], (point[1] + i) % self.L])
        return nb

    def half_sweep(self, check):
        # check = 0 for even, = 1 for odd
        h = np.roll(self.lattice, 1, 1) + np.roll(self.lattice, 1, 0) + np.roll(self.lattice, -1, 1) + np.roll(self.lattice, -1, 0)
        match check:
            case 0:
                mask = self.white
            case 1:
                mask = self.black
        h_filter = h[mask]
        lattice_filter = self.lattice[mask]
        dE = 2 * lattice_filter * h_filter
        prob = np.minimum(1, np.exp(-dE / self.T))
        rand = np.random.random(prob.size)
        decision = np.where(rand < prob, -1, 1)
        self.lattice[mask] *= decision

    def sweep(self, n_sweeps = 1):
        for i in range(n_sweeps):
            self.half_sweep(0)
            self.half_sweep(1)

    def __repr__(self):
        return f"{self.lattice}"

    def M(self): # magnetisation
        return self.lattice.sum()

    def m(self): # magnetisation per spin
        return self.M() / self.N
    
    def E(self): # total energy
        E_sum = 0
        for i in [-1, 1]:
            for j in [0, 1]:
                E_sum += self.lattice * np.roll(self.lattice, i, j)
        return -E_sum.sum() / 2

    def e(self): # energy per spin
        return self.E() / self.N

    def res(self, n_sweeps):
        # response functions: heat capacity and magnetic susceptibility

        # this has to be called AFTER system equilibrated
        # n_sweeps is the # of sweeps we measure for
        E_array = []
        E_sq_array = []
        M_array = []
        M_sq_array = []
        for i in range(n_sweeps):
            self.sweep()
            E = self.E()
            M = self.M()
            E_array.append(E)
            E_sq_array.append(E ** 2)
            M_array.append(abs(M))
            M_sq_array.append(M ** 2)

        t1_c = statistics.mean(E_sq_array)
        t2_c = statistics.mean(E_array) ** 2

        t1_chi = statistics.mean(M_sq_array)
        t2_chi = statistics.mean(M_array) ** 2

        c = 1/self.N * ((t1_c - t2_c) / (self.T ** 2))
        chi = 1/self.N * ((t1_chi - t2_chi) / self.T)

        return c, chi

if __name__ == "__main__":
    print("yay")