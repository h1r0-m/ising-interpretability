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
        self.p1 = math.exp(-4/T)
        self.p2 = math.exp(-8/T)

    def nb(self, point):
        nb = []
        for i in [-1,1]:
            nb.append([(point[0] + i) % self.L, point[1]])
            nb.append([point[0], (point[1] + i) % self.L])
        return nb

    def step(self):
        point = [random.choice(range(self.L)), random.choice(range(self.L))]
        nb = self.nb(point)
        h = 0
        for i in nb:
            h += self.lattice[*i]
        dE = 2 * self.lattice[*point] * h
        match dE:
            case 4:
                p = self.p1
            case 8:
                p = self.p2
            case _:
                p = 1
        r = random.random()
        if r < p:
            self.lattice[*point] *= -1

    def __call__(self, n):
        for i in range(n):
            self.step()

    def sweep(self, n_sweeps = 1):
        for i in range(n_sweeps):
            self.__call__(self.N)

    def __repr__(self):
        return f"{self.lattice}"

    # def equil(self):

    def M(self): # magnetisation
        return self.lattice.sum()

    def m(self): # magnetisation per spin
        return self.M() / self.N
    
    def E(self): # total energy
        E_sum = 0
        for i in range(self.L):
            for j in range(self.L):
                nb = self.nb([i,j])
                for k in nb:
                    E_sum += self.lattice[i,j] * self.lattice[*k]
        return -E_sum / (2)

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