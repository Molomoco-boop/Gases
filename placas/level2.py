"""Nivel 2: modelo numerico, 1D y permanente -> T(x).

Discretizacion por volumenes finitos (enunciado, Nivel 2). El sistema de
ecuaciones tiene la forma generica

    a_i T_i = b_i T_{i+1} + c_i T_{i-1} + d_i      (i = 0 .. N-1)

con (por unidad de area):

  * nodo 0 (contorno fluido A):
        c0 = 0 ; b0 = lam1/dx1 ; a0 = b0 + alphaA
        d0 = qv1 dx1/2 + alphaA TgA
  * nodos genericos placa 1:
        b = c = lam1/dx1 ; a = b + c ; d = qv1 dx1
  * nodo de contacto:
        c = lam1/dx1 ; b = lam2/dx2 ; a = b + c ; d = (qv1 dx1 + qv2 dx2)/2
  * nodos genericos placa 2:
        b = c = lam2/dx2 ; a = b + c ; d = qv2 dx2
  * nodo N-1 (contorno fluido B):
        b_{N-1} = 0 ; c = lam2/dx2 ; a = c + alphaB
        d = qv2 dx2/2 + alphaB TgB

alphaA = alphaA(T_0) y alphaB = alphaB(T_{N-1}) (conveccion natural B1): se itera
sobre el campo de temperaturas (algoritmo 2c del enunciado). El sistema
tridiagonal se resuelve con TDMA.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from .convection import natural_convection_coefficient
from .linalg import tdma
from .mesh import Mesh, build_mesh
from .model import Wall


@dataclass
class Level2Result:
    x: List[float]
    T: List[float]
    alphaA: float
    alphaB: float
    iterations: int
    mesh: Mesh
    convA: object = field(default=None)
    convB: object = field(default=None)

    def heat_flux(self, wall: Wall) -> List[float]:
        """Flujo de calor q(x) en las caras internas (W/m^2)."""
        return _face_heat_flux(wall, self.mesh, self.T)


def _face_heat_flux(wall: Wall, mesh: Mesh, T: List[float]) -> List[float]:
    """q por conduccion en cada cara interna: q = -lam dT/dx ~ cond*(T_i - T_{i+1})."""
    q = []
    for i in range(mesh.N - 1):
        q.append(mesh.cond_e[i] * (T[i] - T[i + 1]))
    return q


def _assemble_steady(wall: Wall, mesh: Mesh, alphaA: float, alphaB: float, t: float):
    s1, s2 = wall.solid1, wall.solid2
    fA, fB = wall.fluidA, wall.fluidB
    qv1, qv2 = s1.qv_at(t), s2.qv_at(t)
    TgA, TgB = fA.Tg_at(t), fB.Tg_at(t)
    N = mesh.N
    N1 = mesh.N1
    dx1 = s1.e / N1
    dx2 = s2.e / mesh.N2

    a = [0.0] * N
    b = [0.0] * N
    c = [0.0] * N
    d = [0.0] * N

    for i in range(N):
        cond_w = mesh.cond_e[i - 1] if i > 0 else 0.0
        cond_e = mesh.cond_e[i] if i < N - 1 else 0.0
        if i == 0:
            b[i] = cond_e
            c[i] = 0.0
            a[i] = cond_e + alphaA
            d[i] = qv1 * dx1 / 2.0 + alphaA * TgA
        elif i == N - 1:
            b[i] = 0.0
            c[i] = cond_w
            a[i] = cond_w + alphaB
            d[i] = qv2 * dx2 / 2.0 + alphaB * TgB
        elif i < N1:
            b[i] = cond_e
            c[i] = cond_w
            a[i] = cond_e + cond_w
            d[i] = qv1 * dx1
        elif i == N1:  # contacto
            b[i] = cond_e
            c[i] = cond_w
            a[i] = cond_e + cond_w
            d[i] = (qv1 * dx1 + qv2 * dx2) / 2.0
        else:
            b[i] = cond_e
            c[i] = cond_w
            a[i] = cond_e + cond_w
            d[i] = qv2 * dx2
    return a, b, c, d


def solve_level2(
    wall: Wall,
    N1: int = 50,
    N2: int = 50,
    tol: float = 1e-9,
    max_iter: int = 500,
) -> Level2Result:
    """Resuelve el Nivel 2 (numerico, 1D, permanente)."""
    mesh = build_mesh(wall, N1, N2)
    fA, fB = wall.fluidA, wall.fluidB
    H = wall.geometry.H
    TgA, TgB = fA.Tg_at(0.0), fB.Tg_at(0.0)

    T = [0.5 * (TgA + TgB)] * mesh.N
    convA = convB = None
    alphaA = alphaB = 0.0

    iterations = 0
    for iterations in range(1, max_iter + 1):
        convA = natural_convection_coefficient(fA, T[0], H, TgA)
        convB = natural_convection_coefficient(fB, T[-1], H, TgB)
        alphaA, alphaB = convA.alpha, convB.alpha
        a, b, c, d = _assemble_steady(wall, mesh, alphaA, alphaB, t=0.0)
        T_new = tdma(a, b, c, d)
        err = max(abs(T_new[i] - T[i]) for i in range(mesh.N))
        T = T_new
        if err < tol:
            break

    return Level2Result(
        x=mesh.x,
        T=T,
        alphaA=alphaA,
        alphaB=alphaB,
        iterations=iterations,
        mesh=mesh,
        convA=convA,
        convB=convB,
    )
