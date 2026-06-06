"""Definicion de datos del problema: solidos, fluidos y geometria.

Convenio de ejes (ver figura del enunciado):

    x : direccion del espesor de las placas (0 -> e1+e2).
    y : direccion vertical (altura H). Es la longitud caracteristica de la
        conveccion natural en placa vertical.
    z : profundidad (anchura W).

El fluido A esta en contacto con la cara x=0 (placa 1) y el fluido B con la
cara x=e1+e2 (placa 2). Los contornos superior, inferior y laterales se
consideran adiabaticos.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Union

Number = Union[float, int]
# Una magnitud puede ser constante (float) o variar en el tiempo: f(t).
TimeVarying = Union[Number, Callable[[float], float]]


def evaluate(value: TimeVarying, t: float = 0.0) -> float:
    """Devuelve el valor de una magnitud (constante o funcion del tiempo)."""
    if callable(value):
        return float(value(t))
    return float(value)


@dataclass
class Solid:
    """Propiedades de una placa solida.

    Atributos
    ---------
    e   : espesor de la placa (m).
    rho : densidad (kg/m^3).
    cp  : calor especifico (J/kg K).
    lam : conductividad termica (W/m K).
    qv  : foco interno de calor (W/m^3). Puede ser constante o funcion qv(t).
    """

    e: float
    rho: float
    cp: float
    lam: float
    qv: TimeVarying = 0.0

    def qv_at(self, t: float = 0.0) -> float:
        return evaluate(self.qv, t)

    @property
    def alpha_diff(self) -> float:
        """Difusividad termica a = lam / (rho cp) (m^2/s)."""
        return self.lam / (self.rho * self.cp)


@dataclass
class Fluid:
    """Propiedades y condiciones de un fluido en conveccion natural.

    Las propiedades termofisicas se suponen evaluadas a la temperatura de
    pelicula Tm = (Tg + Tw)/2 (ver formulario B1). Aqui se introducen como
    valores constantes representativos de esa temperatura de pelicula.

    Atributos
    ---------
    rho  : densidad (kg/m^3).
    cp   : calor especifico (J/kg K).
    lam  : conductividad termica (W/m K).
    mu   : viscosidad dinamica (kg/m s).
    beta : coeficiente de dilatacion volumetrica (1/K).
    Tg   : temperatura del fluido (K o C). Constante o funcion Tg(t).
    p    : presion (Pa). Informativa; no interviene en el calculo.
    """

    rho: float
    cp: float
    lam: float
    mu: float
    beta: float
    Tg: TimeVarying
    p: float = 101325.0

    def Tg_at(self, t: float = 0.0) -> float:
        return evaluate(self.Tg, t)


@dataclass
class Geometry:
    """Dimensiones globales de la pared compuesta.

    H : altura (m). Longitud caracteristica de la conveccion natural.
    W : profundidad / anchura (m). Solo interviene en la potencia total.
    """

    H: float
    W: float = 1.0

    @property
    def face_area(self) -> float:
        """Area de la cara perpendicular a x (m^2)."""
        return self.H * self.W


@dataclass
class Wall:
    """Caso completo: las dos placas, los dos fluidos y la geometria."""

    solid1: Solid
    solid2: Solid
    fluidA: Fluid
    fluidB: Fluid
    geometry: Geometry

    @property
    def thickness(self) -> float:
        return self.solid1.e + self.solid2.e
