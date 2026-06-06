"""Nivel 4: modelo numerico, 2D y transitorio -> T(x,y,t).

Generalizacion bidimensional (espesor x, altura y) del modelo transitorio. Se
emplea un esquema implicito en el tiempo y volumenes finitos en (x,y). Los
contornos superior e inferior (y = 0, y = H) son adiabaticos y los contornos
laterales (x = 0, x = e1+e2) intercambian calor por conveccion natural con los
fluidos A y B.

El sistema 2D se resuelve por barridos linea a linea (TDMA en la direccion x
para cada fila j, con acoplamiento Gauss-Seidel en y), iterando ademas sobre los
coeficientes de conveccion alphaA, alphaB en cada paso de tiempo.

Con coeficiente de conveccion medio uniforme y propiedades constantes, la
solucion no presenta gradientes en y y reproduce exactamente el Nivel 3; el
modelo admite, no obstante, temperaturas de fluido o focos no uniformes en y.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .convection import natural_convection_coefficient
from .linalg import tdma
from .mesh import build_mesh, gen_per_area
from .model import Wall


@dataclass
class Level4Result:
    x: List[float]
    y: List[float]
    times: List[float]
    T_history: List[np.ndarray]  # cada elemento es un array (N, Ny)
    mesh: object = field(default=None)
    steady_reached: bool = False

    @property
    def T_final(self) -> np.ndarray:
        return self.T_history[-1]

    def profile_x(self, time_index: int = -1, j: Optional[int] = None) -> List[float]:
        """Perfil T(x) a una altura dada (por defecto, altura media)."""
        field2d = self.T_history[time_index]
        if j is None:
            j = field2d.shape[1] // 2
        return list(field2d[:, j])


def solve_level4(
    wall: Wall,
    N1: int = 30,
    N2: int = 30,
    Ny: int = 20,
    dt: float = 1.0,
    t_end: float = 3600.0,
    T0=None,
    tol_iter: float = 1e-8,
    max_iter: int = 200,
    steady_tol: Optional[float] = 1e-7,
    save_every: int = 1,
) -> Level4Result:
    """Resuelve el Nivel 4 (numerico, 2D, transitorio).

    Ny es el numero de nodos en la direccion vertical y. Los demas parametros
    son analogos a los del Nivel 3.
    """
    mesh = build_mesh(wall, N1, N2)
    fA, fB = wall.fluidA, wall.fluidB
    H = wall.geometry.H
    N = mesh.N

    y = [H * j / (Ny - 1) for j in range(Ny)]
    dy = H / (Ny - 1)
    dyj = [dy if 0 < j < Ny - 1 else dy / 2.0 for j in range(Ny)]

    cond_e = mesh.cond_e
    lam_width = mesh.lam_width
    cap = mesh.cap

    # Campo inicial.
    T = np.empty((N, Ny))
    if T0 is None:
        Tini = 0.5 * (fA.Tg_at(0.0) + fB.Tg_at(0.0))
        T[:, :] = Tini
    elif callable(T0):
        for i in range(N):
            for j in range(Ny):
                T[i, j] = float(T0(mesh.x[i], y[j]))
    else:
        T[:, :] = float(T0)

    times = [0.0]
    T_history = [T.copy()]

    n_steps = int(round(t_end / dt))
    steady_reached = False
    for step in range(1, n_steps + 1):
        t = step * dt
        T_old = T.copy()
        TgA, TgB = fA.Tg_at(t), fB.Tg_at(t)
        gen = gen_per_area(wall, mesh, t)

        for _ in range(max_iter):
            T_prev = T.copy()

            # Coeficientes de conveccion a partir de la temperatura media de
            # pared (media en y) en cada cara lateral.
            TwA = float(np.mean(T[0, :]))
            TwB = float(np.mean(T[-1, :]))
            alphaA = natural_convection_coefficient(fA, TwA, H, TgA).alpha
            alphaB = natural_convection_coefficient(fB, TwB, H, TgB).alpha

            # Barrido linea a linea: TDMA en x para cada fila j.
            for j in range(Ny):
                a = [0.0] * N
                b = [0.0] * N
                c = [0.0] * N
                d = [0.0] * N
                Aj = dyj[j]
                for i in range(N):
                    aE = cond_e[i] * Aj if i < N - 1 else 0.0
                    aW = cond_e[i - 1] * Aj if i > 0 else 0.0
                    aN = lam_width[i] / dy if j < Ny - 1 else 0.0
                    aS = lam_width[i] / dy if j > 0 else 0.0
                    capT = cap[i] * Aj / dt
                    aP = aE + aW + aN + aS + capT
                    src = gen[i] * Aj + capT * T_old[i, j]
                    if aN > 0.0:
                        src += aN * T[i, j + 1]
                    if aS > 0.0:
                        src += aS * T[i, j - 1]
                    if i == 0:
                        aP += alphaA * Aj
                        src += alphaA * Aj * TgA
                    if i == N - 1:
                        aP += alphaB * Aj
                        src += alphaB * Aj * TgB
                    a[i] = aP
                    b[i] = aE
                    c[i] = aW
                    d[i] = src
                col = tdma(a, b, c, d)
                for i in range(N):
                    T[i, j] = col[i]

            err = float(np.max(np.abs(T - T_prev)))
            if err < tol_iter:
                break

        if step % save_every == 0 or step == n_steps:
            times.append(t)
            T_history.append(T.copy())

        if steady_tol is not None:
            dmax = float(np.max(np.abs(T - T_old)))
            if dmax < steady_tol:
                steady_reached = True
                if times[-1] != t:
                    times.append(t)
                    T_history.append(T.copy())
                break

    return Level4Result(
        x=mesh.x,
        y=y,
        times=times,
        T_history=T_history,
        mesh=mesh,
        steady_reached=steady_reached,
    )
