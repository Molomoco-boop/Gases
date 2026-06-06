"""Nivel 3: modelo numerico, 1D y transitorio (esquema implicito) -> T(x,t).

Misma discretizacion espacial que el Nivel 2 mas el termino transitorio,
integrado con un esquema totalmente implicito. Para cada nodo se anade al
coeficiente diagonal la capacidad termica  rho*cp*Vp/dt  (por unidad de area,
rho*cp*cv_width/dt) y al termino independiente  (rho*cp*cv_width/dt) * T_old:

    aP = aP_perm + cap/dt
    dP = dP_perm + (cap/dt) * T_P^n

Las condiciones de contorno (TgA(t), TgB(t)) y los focos (qv(t)) se evaluan en
t^{n+1} (implicito). En cada paso de tiempo se itera sobre alphaA, alphaB
(conveccion natural, B1) hasta convergencia (algoritmo 3c del enunciado).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from .convection import natural_convection_coefficient
from .level2 import _assemble_steady
from .linalg import tdma
from .mesh import build_mesh
from .model import Wall


@dataclass
class Level3Result:
    x: List[float]
    times: List[float]            # instantes guardados
    T_history: List[List[float]]  # T(x) en cada instante guardado
    alphaA_history: List[float]
    alphaB_history: List[float]
    mesh: object = field(default=None)
    steady_reached: bool = False

    @property
    def T_final(self) -> List[float]:
        return self.T_history[-1]


def solve_level3(
    wall: Wall,
    N1: int = 50,
    N2: int = 50,
    dt: float = 1.0,
    t_end: float = 3600.0,
    T0=None,
    tol_iter: float = 1e-9,
    max_iter: int = 200,
    steady_tol: Optional[float] = 1e-8,
    save_every: int = 1,
) -> Level3Result:
    """Resuelve el Nivel 3 (numerico, 1D, transitorio).

    Parametros
    ----------
    dt        : paso de tiempo (s).
    t_end     : tiempo final de simulacion (s).
    T0        : mapa inicial de temperaturas T(x, t=0). float, lista de N
                valores o funcion T0(x). Por defecto, media de TgA y TgB.
    steady_tol: si no es None, la simulacion se detiene cuando el cambio maximo
                de temperatura por paso es menor que steady_tol (permanente).
    save_every: cada cuantos pasos se guarda el campo de temperaturas.
    """
    mesh = build_mesh(wall, N1, N2)
    fA, fB = wall.fluidA, wall.fluidB
    H = wall.geometry.H
    N = mesh.N

    # Mapa inicial de temperaturas.
    if T0 is None:
        Tini = 0.5 * (fA.Tg_at(0.0) + fB.Tg_at(0.0))
        T = [Tini] * N
    elif callable(T0):
        T = [float(T0(xi)) for xi in mesh.x]
    elif isinstance(T0, (list, tuple)):
        if len(T0) != N:
            raise ValueError("T0 (lista) debe tener N1+N2+1 valores")
        T = [float(v) for v in T0]
    else:
        T = [float(T0)] * N

    times = [0.0]
    T_history = [T[:]]
    alphaA_history: List[float] = []
    alphaB_history: List[float] = []

    n_steps = int(round(t_end / dt))
    steady_reached = False
    t = 0.0
    for step in range(1, n_steps + 1):
        t = step * dt
        T_old = T[:]
        T_guess = T[:]
        alphaA = alphaB = 0.0
        for _ in range(max_iter):
            convA = natural_convection_coefficient(fA, T_guess[0], H, fA.Tg_at(t))
            convB = natural_convection_coefficient(fB, T_guess[-1], H, fB.Tg_at(t))
            alphaA, alphaB = convA.alpha, convB.alpha
            a, b, c, d = _assemble_steady(wall, mesh, alphaA, alphaB, t=t)
            # Anadir termino transitorio implicito.
            for i in range(N):
                cap_dt = mesh.cap[i] / dt
                a[i] += cap_dt
                d[i] += cap_dt * T_old[i]
            T_new = tdma(a, b, c, d)
            err = max(abs(T_new[i] - T_guess[i]) for i in range(N))
            T_guess = T_new
            if err < tol_iter:
                break
        T = T_guess

        if step % save_every == 0 or step == n_steps:
            times.append(t)
            T_history.append(T[:])
            alphaA_history.append(alphaA)
            alphaB_history.append(alphaB)

        if steady_tol is not None:
            dmax = max(abs(T[i] - T_old[i]) for i in range(N))
            if dmax < steady_tol:
                steady_reached = True
                if times[-1] != t:
                    times.append(t)
                    T_history.append(T[:])
                    alphaA_history.append(alphaA)
                    alphaB_history.append(alphaB)
                break

    return Level3Result(
        x=mesh.x,
        times=times,
        T_history=T_history,
        alphaA_history=alphaA_history,
        alphaB_history=alphaB_history,
        mesh=mesh,
        steady_reached=steady_reached,
    )
