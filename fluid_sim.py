import numpy as np
from numba import njit


@njit(cache=True, fastmath=True)
def set_bnd(b, x, N):
    for i in range(1, N + 1):
        x[0, i] = -x[1, i] if b == 1 else x[1, i]
        x[N + 1, i] = -x[N, i] if b == 1 else x[N, i]
        x[i, 0] = -x[i, 1] if b == 2 else x[i, 1]
        x[i, N + 1] = -x[i, N] if b == 2 else x[i, N]
    x[0, 0] = 0.5 * (x[1, 0] + x[0, 1])
    x[0, N + 1] = 0.5 * (x[1, N + 1] + x[0, N])
    x[N + 1, 0] = 0.5 * (x[N, 0] + x[N + 1, 1])
    x[N + 1, N + 1] = 0.5 * (x[N, N + 1] + x[N + 1, N])


@njit(cache=True, fastmath=True)
def add_source(x, s, dt, N):
    for i in range(N + 2):
        for j in range(N + 2):
            x[i, j] += dt * s[i, j]


@njit(cache=True, fastmath=True)
def lin_solve(b, x, x0, a, c, iters, N):
    inv_c = 1.0 / c
    for _ in range(iters):
        for i in range(1, N + 1):
            for j in range(1, N + 1):
                x[i, j] = (x0[i, j] + a * (x[i - 1, j] + x[i + 1, j] + x[i, j - 1] + x[i, j + 1])) * inv_c
        set_bnd(b, x, N)


@njit(cache=True, fastmath=True)
def diffuse(b, x, x0, diff, dt, iters, N):
    a = dt * diff * N * N
    lin_solve(b, x, x0, a, 1.0 + 4.0 * a, iters, N)


@njit(cache=True, fastmath=True)
def advect(b, d, d0, u, v, dt, N):
    dt0 = dt * N
    for i in range(1, N + 1):
        for j in range(1, N + 1):
            x = i - dt0 * u[i, j]
            y = j - dt0 * v[i, j]
            if x < 0.5:
                x = 0.5
            if x > N + 0.5:
                x = N + 0.5
            i0 = int(np.floor(x))
            i1 = i0 + 1
            if y < 0.5:
                y = 0.5
            if y > N + 0.5:
                y = N + 0.5
            j0 = int(np.floor(y))
            j1 = j0 + 1
            s1 = x - i0
            s0 = 1.0 - s1
            t1 = y - j0
            t0 = 1.0 - t1
            d[i, j] = s0 * (t0 * d0[i0, j0] + t1 * d0[i0, j1]) + s1 * (t0 * d0[i1, j0] + t1 * d0[i1, j1])
    set_bnd(b, d, N)


@njit(cache=True, fastmath=True)
def project(u, v, p, div, iters, N):
    for i in range(1, N + 1):
        for j in range(1, N + 1):
            div[i, j] = -0.5 * (u[i + 1, j] - u[i - 1, j] + v[i, j + 1] - v[i, j - 1]) / N
            p[i, j] = 0.0
    set_bnd(0, div, N)
    set_bnd(0, p, N)
    lin_solve(0, p, div, 1.0, 4.0, iters, N)
    for i in range(1, N + 1):
        for j in range(1, N + 1):
            u[i, j] -= 0.5 * N * (p[i + 1, j] - p[i - 1, j])
            v[i, j] -= 0.5 * N * (p[i, j + 1] - p[i, j - 1])
    set_bnd(1, u, N)
    set_bnd(2, v, N)


class StableFluid:
    def __init__(self, N=128, diff=0.0, visc=0.0, dt=0.1, iters=20):
        self.N = int(N)
        self.dt = float(dt)
        self.diff = float(diff)
        self.visc = float(visc)
        self.iters = int(iters)
        s = (self.N + 2, self.N + 2)
        self.u = np.zeros(s, dtype=np.float64)
        self.v = np.zeros(s, dtype=np.float64)
        self.u_prev = np.zeros(s, dtype=np.float64)
        self.v_prev = np.zeros(s, dtype=np.float64)
        self.dens = np.zeros(s, dtype=np.float64)
        self.dens_prev = np.zeros(s, dtype=np.float64)
        self._p = np.zeros(s, dtype=np.float64)
        self._div = np.zeros(s, dtype=np.float64)

    def add_density(self, x, y, amount, radius=1):
        x = int(x)
        y = int(y)
        if x < 1 or x > self.N or y < 1 or y > self.N:
            return
        for i in range(-radius, radius + 1):
            for j in range(-radius, radius + 1):
                xi = x + i
                yj = y + j
                if 1 <= xi <= self.N and 1 <= yj <= self.N:
                    w = 1.0 - (abs(i) + abs(j)) / (2.0 * radius + 1.0) if radius > 0 else 1.0
                    self.dens_prev[xi, yj] += amount * w

    def add_velocity(self, x, y, amount_u, amount_v, radius=1):
        x = int(x)
        y = int(y)
        if x < 1 or x > self.N or y < 1 or y > self.N:
            return
        for i in range(-radius, radius + 1):
            for j in range(-radius, radius + 1):
                xi = x + i
                yj = y + j
                if 1 <= xi <= self.N and 1 <= yj <= self.N:
                    w = 1.0 - (abs(i) + abs(j)) / (2.0 * radius + 1.0) if radius > 0 else 1.0
                    self.u_prev[xi, yj] += amount_u * w
                    self.v_prev[xi, yj] += amount_v * w

    def step(self):
        N = self.N
        dt = self.dt
        diffuse(1, self.u_prev, self.u_prev, self.visc, dt, self.iters, N)
        diffuse(2, self.v_prev, self.v_prev, self.visc, dt, self.iters, N)
        for i in range(N + 2):
            for j in range(N + 2):
                self.u[i, j] += self.u_prev[i, j]
                self.v[i, j] += self.v_prev[i, j]
        project(self.u, self.v, self._p, self._div, self.iters, N)
        self.u_prev[:, :] = self.u
        self.v_prev[:, :] = self.v
        advect(1, self.u, self.u_prev, self.u_prev, self.v_prev, dt, N)
        advect(2, self.v, self.v_prev, self.u_prev, self.v_prev, dt, N)
        project(self.u, self.v, self._p, self._div, self.iters, N)
        add_source(self.dens, self.dens_prev, dt, N)
        self.dens_prev.fill(0.0)
        diffuse(0, self.dens_prev, self.dens, self.diff, dt, self.iters, N)
        advect(0, self.dens, self.dens_prev, self.u, self.v, dt, N)
        self.u_prev.fill(0.0)
        self.v_prev.fill(0.0)

    def density_view(self):
        return self.dens[1:self.N + 1, 1:self.N + 1]
