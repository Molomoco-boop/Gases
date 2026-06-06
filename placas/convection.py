"""Coeficiente de conveccion natural en placa vertical.

Correlacion del formulario adjunto, Seccion B1 ("Natural/free convection",
placa vertical / cilindro vertical de gran diametro, longitud caracteristica
X = L = H, la altura de la placa):

    Nu = C * Ra^n * K            (Ra = Gr * Pr,  propiedades a Tm = (Tw+Tf)/2)

con (tabla B1, placa vertical):

    * Laminar    (Ra <= 1e9):  C = 0.8 ,  n = 1/4 ,
                               K = [1 + (1 + 1/sqrt(Pr))^2]^(-1/4)
    * Turbulento (Ra  > 1e9):  C = 0.0246 , n = 2/5 ,
                               K = [Pr^(1/6) / (1 + 0.494 Pr^(2/3))]^(2/5)

Numeros adimensionales (notacion de B1):

    Pr = mu cp / lam
    Gr = g beta rho^2 |Tw - Tf| X^3 / mu^2
    Ra = Gr Pr

Coeficiente medio:  alpha = lam * Nu / X

Esta es exactamente la formulacion del apartado 1b) del enunciado.
"""

from __future__ import annotations

from dataclasses import dataclass

from .model import Fluid

G_ACCEL = 9.81  # m/s^2 (formulario B1)
RA_LAMINAR_LIMIT = 1.0e9  # Gr*Pr <= 1e9 -> flujo laminar


@dataclass
class ConvectionResult:
    alpha: float  # coeficiente medio de conveccion (W/m^2 K)
    Pr: float
    Gr: float
    Ra: float
    Nu: float
    regime: str  # "laminar" o "turbulento"
    Tm: float  # temperatura de pelicula utilizada (K o C)


def natural_convection_coefficient(
    fluid: Fluid,
    wall_temperature: float,
    characteristic_length: float,
    fluid_temperature: float | None = None,
) -> ConvectionResult:
    """Calcula el coeficiente medio de conveccion natural (formulario B1).

    Parametros
    ----------
    fluid : propiedades del fluido (evaluadas a la temperatura de pelicula).
    wall_temperature : temperatura de la pared en contacto, Tw.
    characteristic_length : altura de la placa, X = H (m).
    fluid_temperature : temperatura del fluido Tf; si es None se usa fluid.Tg.
    """
    Tf = fluid.Tg_at(0.0) if fluid_temperature is None else fluid_temperature
    Tw = wall_temperature
    Tm = 0.5 * (Tw + Tf)

    Pr = fluid.mu * fluid.cp / fluid.lam
    dT = abs(Tw - Tf)
    Gr = (
        G_ACCEL
        * fluid.beta
        * fluid.rho ** 2
        * dT
        * characteristic_length ** 3
        / fluid.mu ** 2
    )
    Ra = Gr * Pr

    if Ra <= RA_LAMINAR_LIMIT:
        C, n = 0.8, 0.25
        K = (1.0 + (1.0 + 1.0 / Pr ** 0.5) ** 2) ** (-0.25)
        regime = "laminar"
    else:
        C, n = 0.0246, 0.4
        K = (Pr ** (1.0 / 6.0) / (1.0 + 0.494 * Pr ** (2.0 / 3.0))) ** 0.4
        regime = "turbulento"

    # Si dT -> 0 no hay flotabilidad: Ra -> 0 y Nu -> 0 (alpha -> 0).
    Nu = C * Ra ** n * K if Ra > 0.0 else 0.0
    alpha = fluid.lam * Nu / characteristic_length

    return ConvectionResult(
        alpha=alpha, Pr=Pr, Gr=Gr, Ra=Ra, Nu=Nu, regime=regime, Tm=Tm
    )
