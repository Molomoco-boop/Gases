"""Malla de volumenes finitos 1D para la pared compuesta (Niveles 2 y 3).

Se generan N1 volumenes de control (VC) en la placa 1 y N2 en la placa 2,
uniformemente repartidos:  dx1 = e1/N1 ,  dx2 = e2/N2.

Numeracion de nodos (i = 0 .. N-1, con N = N1 + N2 + 1):

  * nodo 0            : superficie x = 0      (medio VC, contorno fluido A)
  * nodos 1 .. N1-1   : interiores de la placa 1
  * nodo N1           : nodo de contacto en x = e1 (VC a caballo de las 2 placas)
  * nodos N1+1..N-2   : interiores de la placa 2
  * nodo N-1          : superficie x = e1+e2  (medio VC, contorno fluido B)

Todas las magnitudes se manejan por unidad de area de la cara (H*W), ya que el
area es uniforme y se cancela en las temperaturas; la potencia total se obtiene
multiplicando despues por el area.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .model import Wall


@dataclass
class Mesh:
    x: List[float]            # posicion de cada nodo (m)
    cv_width: List[float]     # anchura del VC de cada nodo (m)
    cap: List[float]          # capacidad termica por area: rho*cp*cv_width (J/m^2 K)
    cond_e: List[float]       # conductancia a la cara este (con el nodo i+1): lam/dx
    lam_width: List[float]    # lam * cv_width de cada nodo (W/K), util en 2D
    N1: int
    N2: int

    @property
    def N(self) -> int:
        return len(self.x)

    @property
    def i_contact(self) -> int:
        return self.N1


def build_mesh(wall: Wall, N1: int, N2: int) -> Mesh:
    s1, s2 = wall.solid1, wall.solid2
    dx1 = s1.e / N1
    dx2 = s2.e / N2
    N = N1 + N2 + 1

    x: List[float] = []
    cv_width: List[float] = []
    cap: List[float] = []
    lam_width: List[float] = []

    for i in range(N):
        if i <= N1:
            x.append(i * dx1)
        else:
            x.append(s1.e + (i - N1) * dx2)

        if i == 0:
            cv_width.append(dx1 / 2.0)
            cap.append(s1.rho * s1.cp * dx1 / 2.0)
            lam_width.append(s1.lam * dx1 / 2.0)
        elif i < N1:
            cv_width.append(dx1)
            cap.append(s1.rho * s1.cp * dx1)
            lam_width.append(s1.lam * dx1)
        elif i == N1:  # nodo de contacto
            cv_width.append(dx1 / 2.0 + dx2 / 2.0)
            cap.append(s1.rho * s1.cp * dx1 / 2.0 + s2.rho * s2.cp * dx2 / 2.0)
            lam_width.append(s1.lam * dx1 / 2.0 + s2.lam * dx2 / 2.0)
        elif i < N - 1:
            cv_width.append(dx2)
            cap.append(s2.rho * s2.cp * dx2)
            lam_width.append(s2.lam * dx2)
        else:
            cv_width.append(dx2 / 2.0)
            cap.append(s2.rho * s2.cp * dx2 / 2.0)
            lam_width.append(s2.lam * dx2 / 2.0)

    # Conductancias entre nodos contiguos (caras internas).
    cond_e: List[float] = []
    for i in range(N - 1):
        if i < N1:  # cara dentro de la placa 1
            cond_e.append(s1.lam / dx1)
        else:       # cara dentro de la placa 2
            cond_e.append(s2.lam / dx2)

    return Mesh(
        x=x,
        cv_width=cv_width,
        cap=cap,
        cond_e=cond_e,
        lam_width=lam_width,
        N1=N1,
        N2=N2,
    )


def gen_per_area(wall: Wall, mesh: Mesh, t: float = 0.0) -> List[float]:
    """Foco interno integrado en cada VC, por unidad de area (W/m^2).

    Equivale a qv * (anchura del VC), tratando el nodo de contacto como suma de
    las contribuciones de cada placa.
    """
    s1, s2 = wall.solid1, wall.solid2
    qv1, qv2 = s1.qv_at(t), s2.qv_at(t)
    N = mesh.N
    N1 = mesh.N1
    dx1 = s1.e / N1
    dx2 = s2.e / mesh.N2
    g: List[float] = []
    for i in range(N):
        if i == 0:
            g.append(qv1 * dx1 / 2.0)
        elif i < N1:
            g.append(qv1 * dx1)
        elif i == N1:
            g.append((qv1 * dx1 + qv2 * dx2) / 2.0)
        elif i < N - 1:
            g.append(qv2 * dx2)
        else:
            g.append(qv2 * dx2 / 2.0)
    return g
