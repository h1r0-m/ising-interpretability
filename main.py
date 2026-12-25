import numpy as np
import random
import math
import matplotlib.pyplot as plt

class Lattice:
    def __init__(self, L, T):
        self.L = L
        self.N = L ** 2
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

    def sweep(self):
        self.__call__(self.N)

    def __repr__(self):
        return f"{self.lattice}"

    # def equil(self):


    def m(self): # magnetisation per spin
        m = 1/self.N * self.lattice.sum()
        return abs(m)
    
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

    

if __name__ == "__main__":
    l = Lattice(16, 5)
    e_array = [l.e()]
    m_array = [l.m()]
    for i in range(2000):
        l.sweep()
        e_array.append(l.e())
        m_array.append(l.m())

    plt.figure(figsize = (10,6))
    plt.plot(range(0, 2001), e_array)
    plt.xlabel("# of sweeps")
    plt.ylabel("e")

    plt.figure(figsize = (10,6))
    plt.plot(range(0, 2001), m_array)
    plt.xlabel("# of sweeps")
    plt.ylabel("abs(m)")

    plt.show()