"""Nivel 1: modelo analitico, 1D y permanente, propiedades constantes -> T(x).

Se resuelven las temperaturas de pared (T_w1, T_w2, T_w3) mediante el sistema de
3 ecuaciones del enunciado (pagina del Nivel 1, ecuaciones 1, 2 y 3):

  (1)  x=0:     alphaA (TgA - Tw1) = -qv1 e1/2 - lam1 (Tw2 - Tw1)/e1
  (2)  x=e1:    qv1 e1/2 - lam1 (Tw2 - Tw1)/e1 = -qv2 e2/2 - lam2 (Tw3 - Tw2)/e2
  (3)  x=e2:    qv2 e2/2 - lam2 (Tw3 - Tw2)/e2 = alphaB (Tw3 - TgB)

con alphaA = alphaA(Tw1) y alphaB = alphaB(Tw3) (conveccion natural, B1), por lo
que el sistema se resuelve de forma iterativa (algoritmo 1c del enunciado).

Conocidas las temperaturas de pared, el perfil dentro de cada placa es la
solucion general de  d2T/dx2 + qv/lam = 0  con temperaturas de pared conocidas
(formula del enunciado, pagina 1):

    T(x) = Two - (qv/2 lam)(x - e) x + (Twe - Two)/e * x
    q(x) = qv (x - e/2) - lam (Twe - Two)/e
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from .convection import natural_convection_coefficient
from .model import Wall


@dataclass
class Level1Result:
    Tw: List[float]  # [Tw1, Tw2, Tw3]
    alphaA: float
    alphaB: float
    x: List[float]  # malla de muestreo del perfil
    T: List[float]  # T(x)
    q: List[float]  # q(x) (flujo de calor por unidad de area, W/m^2)
    iterations: int
    convA: object = field(default=None)
    convB: object = field(default=None)

    @property
    def q_through(self) -> float:
        """Flujo de calor que atraviesa la pared (media de los extremos)."""
        return 0.5 * (self.q[0] + self.q[-1])


def _solve_wall_temperatures(wall: Wall, alphaA: float, alphaB: float):
    s1, s2 = wall.solid1, wall.solid2
    fA, fB = wall.fluidA, wall.fluidB
    g1 = s1.lam / s1.e
    g2 = s2.lam / s2.e
    qv1, qv2 = s1.qv_at(0.0), s2.qv_at(0.0)
    TgA, TgB = fA.Tg_at(0.0), fB.Tg_at(0.0)

    # Sistema 3x3:  M [Tw1, Tw2, Tw3]^T = r
    M = [
        [alphaA + g1, -g1, 0.0],
        [g1, -(g1 + g2), g2],
        [0.0, g2, -(g2 + alphaB)],
    ]
    r = [
        qv1 * s1.e / 2.0 + alphaA * TgA,
        -(qv1 * s1.e + qv2 * s2.e) / 2.0,
        -qv2 * s2.e / 2.0 - alphaB * TgB,
    ]
    return _gauss3(M, r)


def _gauss3(M, r):
    """Eliminacion de Gauss para un sistema 3x3."""
    a = [row[:] for row in M]
    b = r[:]
    n = 3
    for k in range(n):
        piv = a[k][k]
        for j in range(k, n):
            a[k][j] /= piv
        b[k] /= piv
        for i in range(n):
            if i != k:
                f = a[i][k]
                for j in range(k, n):
                    a[i][j] -= f * a[k][j]
                b[i] -= f * b[k]
    return b


def _profile(wall: Wall, Tw, n_per_plate: int = 50):
    s1, s2 = wall.solid1, wall.solid2
    qv1, qv2 = s1.qv_at(0.0), s2.qv_at(0.0)
    xs: List[float] = []
    Ts: List[float] = []
    qs: List[float] = []

    def plate(e, lam, qv, Two, Twe, x0, include_first):
        start = 0 if include_first else 1
        for k in range(start, n_per_plate + 1):
            xi = e * k / n_per_plate
            T = Two - (qv / (2.0 * lam)) * (xi - e) * xi + (Twe - Two) / e * xi
            q = qv * (xi - e / 2.0) - lam * (Twe - Two) / e
            xs.append(x0 + xi)
            Ts.append(T)
            qs.append(q)

    plate(s1.e, s1.lam, qv1, Tw[0], Tw[1], 0.0, include_first=True)
    plate(s2.e, s2.lam, qv2, Tw[1], Tw[2], s1.e, include_first=False)
    return xs, Ts, qs


def solve_level1(
    wall: Wall,
    tol: float = 1e-9,
    max_iter: int = 200,
    n_per_plate: int = 50,
) -> Level1Result:
    """Resuelve el Nivel 1 (analitico, permanente, propiedades constantes)."""
    fA, fB = wall.fluidA, wall.fluidB
    H = wall.geometry.H
    TgA, TgB = fA.Tg_at(0.0), fB.Tg_at(0.0)

    # Estimacion inicial de temperaturas de pared.
    Tw = [TgA, 0.5 * (TgA + TgB), TgB]
    convA = convB = None
    alphaA = alphaB = 0.0

    iterations = 0
    for iterations in range(1, max_iter + 1):
        convA = natural_convection_coefficient(fA, Tw[0], H, TgA)
        convB = natural_convection_coefficient(fB, Tw[2], H, TgB)
        alphaA, alphaB = convA.alpha, convB.alpha
        Tw_new = _solve_wall_temperatures(wall, alphaA, alphaB)
        err = max(abs(Tw_new[i] - Tw[i]) for i in range(3))
        Tw = Tw_new
        if err < tol:
            break

    x, T, q = _profile(wall, Tw, n_per_plate)
    return Level1Result(
        Tw=Tw,
        alphaA=alphaA,
        alphaB=alphaB,
        x=x,
        T=T,
        q=q,
        iterations=iterations,
        convA=convA,
        convB=convB,
    )
