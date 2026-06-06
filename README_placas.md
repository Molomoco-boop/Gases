# Pared plana compuesta entre dos fluidos (problema combinado de Termotecnia)

Laboratorio virtual que calcula la distribucion de temperaturas y de flujos de
calor en una **placa plana compuesta de dos materiales** que separa dos fluidos
a temperaturas conocidas (`T_gA`, `T_gB`). Los fluidos intercambian calor con
las placas por **conveccion natural (libre)**; los contornos superior, inferior
y laterales se consideran adiabaticos. Se admiten focos internos de calor en los
solidos (`qv1`, `qv2`), constantes o variables en el tiempo.

Este codigo resuelve el enunciado del problema (`plaques`) implementando los
cuatro niveles de simulacion alli descritos.

## Niveles de simulacion

| Nivel | Modelo | Dimension | Regimen | Resultado | Modulo |
|-------|--------|-----------|---------|-----------|--------|
| 1 | Analitico (propiedades constantes) | 1D | Permanente | `T(x)` | `placas/level1.py` |
| 2 | Numerico (volumenes finitos + TDMA) | 1D | Permanente | `T(x)` | `placas/level2.py` |
| 3 | Numerico (esquema implicito) | 1D | Transitorio | `T(x,t)` | `placas/level3.py` |
| 4 | Numerico (linea a linea) | 2D | Transitorio | `T(x,y,t)` | `placas/level4.py` |

Ejes: `x` espesor (`0 -> e1+e2`), `y` altura (`H`, longitud caracteristica de la
conveccion), `z` profundidad (`W`). El fluido A esta en `x=0` y el fluido B en
`x=e1+e2`.

## Coeficiente de conveccion natural

Se emplea la correlacion de **placa vertical** de la **Seccion B1** del
formulario adjunto (`Formulae-v3.2a.pdf`), con longitud caracteristica `X = H`:

```
Nu = C * Ra^n * K          (Ra = Gr * Pr,  propiedades a Tm = (Tw + Tf)/2)
Pr = mu cp / lam
Gr = g beta rho^2 |Tw - Tf| H^3 / mu^2
alpha = lam * Nu / H        (flujo: q = alpha (Tw - Tf))
```

con los coeficientes de la tabla **B1** (placa vertical):

- Laminar (`Ra <= 1e9`): `C = 0.8`, `n = 1/4`, `K = [1 + (1 + 1/sqrt(Pr))^2]^(-1/4)`
- Turbulento (`Ra > 1e9`): `C = 0.0246`, `n = 2/5`, `K = [Pr^(1/6) / (1 + 0.494 Pr^(2/3))]^(2/5)`

Como `alpha` depende de la temperatura de pared, todos los niveles iteran sobre
el campo de temperaturas hasta convergencia (algoritmos 1c, 2c y 3c del
enunciado).

## Discretizacion (Niveles 2-4)

Volumenes finitos con `N1` VC en la placa 1 y `N2` en la placa 2
(`dx1 = e1/N1`, `dx2 = e2/N2`). El sistema resultante tiene la forma generica del
enunciado y se resuelve con el **TDMA** (algoritmo de Thomas) de coeficientes
variables:

```
a_i T_i = b_i T_{i+1} + c_i T_{i-1} + d_i        (i = 1 .. N1+N2+1)
```

El Nivel 3 anade el termino transitorio implicito `rho cp Vp/dt`, y el Nivel 4
generaliza la formulacion a 2D (conduccion en `x` e `y`, conveccion lateral y
contornos `y` adiabaticos) resuelta por barridos linea a linea.

## Uso

```bash
pip install -r requirements.txt
python example.py        # resuelve y compara los cuatro niveles
```

Ejemplo minimo en Python:

```python
from placas import Fluid, Geometry, Solid, Wall, solve_level1, solve_level2

placa1 = Solid(e=0.10, rho=1600, cp=840, lam=0.70, qv=0.0)   # ladrillo
placa2 = Solid(e=0.05, rho=40,   cp=1200, lam=0.040, qv=0.0) # aislante
aireA  = Fluid(rho=1.09, cp=1007, lam=0.0275, mu=1.95e-5, beta=1/313, Tg=323.15)
aireB  = Fluid(rho=1.20, cp=1007, lam=0.0255, mu=1.82e-5, beta=1/293, Tg=293.15)
wall   = Wall(placa1, placa2, aireA, aireB, Geometry(H=1.0, W=1.0))

r = solve_level1(wall)
print(r.Tw, r.alphaA, r.alphaB, r.q_through)
```

Las condiciones variables en el tiempo (`T_gA(t)`, `T_gB(t)`, `qv(t)`) se
introducen pasando funciones en lugar de numeros, p. ej.
`Fluid(..., Tg=lambda t: 323.15 + 10*math.sin(2*math.pi*t/3600))`.

## Verificacion

`python -m pytest -q` comprueba la consistencia entre niveles:

- Nivel 2 reproduce el Nivel 1 (con y sin focos internos).
- Nivel 3 tiende al Nivel 2 cuando `t -> infinito`.
- Nivel 4 (con `alpha` medio uniforme) reproduce el Nivel 3 sin gradiente en `y`.
- Balances de energia globales y seleccion de regimen laminar/turbulento.

Para el caso de ejemplo, los cuatro niveles coinciden en las temperaturas de
pared (`Tw1 = 316.94 K`, `Tw3 = 299.23 K`) y en el flujo de calor
(`q = 12.72 W/m^2`).
