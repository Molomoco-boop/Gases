"""Resolucion de sistemas tridiagonales (TDMA / algoritmo de Thomas).

El sistema de ecuaciones de discretizacion del enunciado tiene la forma
generica (valida tambien para los nodos de contorno con c_1 = 0 y b_N = 0):

    a_i T_i = b_i T_{i+1} + c_i T_{i-1} + d_i      (i = 1 .. N)

Este modulo resuelve ese sistema con el TDMA de coeficientes variables, tal y
como se indica en el enunciado (Nivel 2, apartado 4).
"""

from __future__ import annotations

from typing import List, Sequence


def tdma(
    a: Sequence[float],
    b: Sequence[float],
    c: Sequence[float],
    d: Sequence[float],
) -> List[float]:
    """Resuelve a_i T_i = b_i T_{i+1} + c_i T_{i-1} + d_i.

    b es el acoplamiento con el nodo i+1 (Este) y c con el nodo i-1 (Oeste).
    Debe cumplirse c[0] = 0 y b[N-1] = 0 (nodos de contorno).
    """
    n = len(a)
    if not (len(b) == len(c) == len(d) == n):
        raise ValueError("a, b, c, d deben tener la misma longitud")

    P = [0.0] * n
    Q = [0.0] * n

    # Recorrido hacia adelante.
    denom0 = a[0]
    P[0] = b[0] / denom0
    Q[0] = d[0] / denom0
    for i in range(1, n):
        denom = a[i] - c[i] * P[i - 1]
        P[i] = b[i] / denom
        Q[i] = (d[i] + c[i] * Q[i - 1]) / denom

    # Sustitucion hacia atras.
    T = [0.0] * n
    T[n - 1] = Q[n - 1]
    for i in range(n - 2, -1, -1):
        T[i] = P[i] * T[i + 1] + Q[i]
    return T
