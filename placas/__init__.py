"""Laboratorio virtual: placa plana compuesta de dos materiales entre dos fluidos.

Implementa los cuatro niveles de simulacion descritos en el enunciado del
problema combinado de Termotecnia:

* Nivel 1: modelo analitico, 1D y permanente, propiedades constantes  -> T(x)
* Nivel 2: modelo numerico, 1D y permanente                           -> T(x)
* Nivel 3: modelo numerico, 1D y transitorio (esquema implicito)      -> T(x,t)
* Nivel 4: modelo numerico, 2D y transitorio                          -> T(x,y,t)

El coeficiente de conveccion natural se obtiene de la correlacion de placa
vertical de la Seccion B1 del formulario adjunto (Formulae-v3.2a.pdf).
"""

from .model import Solid, Fluid, Geometry, Wall
from .convection import natural_convection_coefficient, ConvectionResult
from .level1 import solve_level1, Level1Result
from .level2 import solve_level2, Level2Result
from .level3 import solve_level3, Level3Result
from .level4 import solve_level4, Level4Result

__all__ = [
    "Solid",
    "Fluid",
    "Geometry",
    "Wall",
    "natural_convection_coefficient",
    "ConvectionResult",
    "solve_level1",
    "Level1Result",
    "solve_level2",
    "Level2Result",
    "solve_level3",
    "Level3Result",
    "solve_level4",
    "Level4Result",
]
