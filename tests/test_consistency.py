"""Pruebas de consistencia entre los cuatro niveles de simulacion.

Se ejecutan con pytest:  python -m pytest -q
"""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from placas import (  # noqa: E402
    Fluid,
    Geometry,
    Solid,
    Wall,
    natural_convection_coefficient,
    solve_level1,
    solve_level2,
    solve_level3,
    solve_level4,
)


def make_wall(qv1=0.0, qv2=0.0, TgA=323.15, TgB=293.15):
    placa1 = Solid(e=0.10, rho=1600.0, cp=840.0, lam=0.70, qv=qv1)
    placa2 = Solid(e=0.05, rho=40.0, cp=1200.0, lam=0.040, qv=qv2)
    aireA = Fluid(rho=1.09, cp=1007.0, lam=0.0275, mu=1.95e-5, beta=1 / 313.0, Tg=TgA)
    aireB = Fluid(rho=1.20, cp=1007.0, lam=0.0255, mu=1.82e-5, beta=1 / 293.0, Tg=TgB)
    return Wall(placa1, placa2, aireA, aireB, Geometry(H=1.0, W=1.0))


def test_level1_vs_level2_no_generation():
    wall = make_wall()
    r1 = solve_level1(wall)
    r2 = solve_level2(wall, N1=100, N2=100)
    assert abs(r1.Tw[0] - r2.T[0]) < 1e-6
    assert abs(r1.Tw[2] - r2.T[-1]) < 1e-6
    assert abs(r1.alphaA - r2.alphaA) < 1e-6
    assert abs(r1.alphaB - r2.alphaB) < 1e-6


def test_level1_vs_level2_with_generation():
    wall = make_wall(qv1=500.0, qv2=2000.0)
    r1 = solve_level1(wall)
    r2 = solve_level2(wall, N1=120, N2=120)
    # Temperaturas de pared y de contacto.
    assert abs(r1.Tw[0] - r2.T[0]) < 1e-4
    assert abs(r1.Tw[1] - r2.T[r2.mesh.i_contact]) < 1e-4
    assert abs(r1.Tw[2] - r2.T[-1]) < 1e-4


def test_energy_balance_steady_no_generation():
    # Sin focos: el flujo que entra por A debe salir por B.
    wall = make_wall()
    r2 = solve_level2(wall, N1=80, N2=80)
    q = r2.heat_flux(wall)
    assert max(abs(qi - q[0]) for qi in q) < 1e-6  # flujo uniforme


def test_energy_balance_convection_consistency():
    # Sin focos, el flujo conductivo en la pared coincide con el convectivo
    # en cada cara, alpha*(Tg - Tw).
    wall = make_wall()
    r2 = solve_level2(wall, N1=80, N2=80)
    q = r2.heat_flux(wall)
    TgA = wall.fluidA.Tg_at(0.0)
    TgB = wall.fluidB.Tg_at(0.0)
    qA = r2.alphaA * (TgA - r2.T[0])
    qB = r2.alphaB * (r2.T[-1] - TgB)
    assert abs(qA - q[0]) < 1e-6
    assert abs(qB - q[-1]) < 1e-6


def test_energy_balance_with_generation():
    # Balance global: q_convectivo_salida - q_convectivo_entrada = generacion.
    wall = make_wall(qv1=300.0, qv2=1000.0)
    r2 = solve_level2(wall, N1=80, N2=80)
    TgA = wall.fluidA.Tg_at(0.0)
    TgB = wall.fluidB.Tg_at(0.0)
    q_in_A = r2.alphaA * (TgA - r2.T[0])     # entra desde el fluido A
    q_out_B = r2.alphaB * (r2.T[-1] - TgB)   # sale hacia el fluido B
    gen_total = 300.0 * wall.solid1.e + 1000.0 * wall.solid2.e  # W/m2
    assert abs((q_out_B - q_in_A) - gen_total) < 1e-3


def test_level3_steady_state_matches_level2():
    wall = make_wall(qv1=300.0, qv2=1000.0)
    r2 = solve_level2(wall, N1=60, N2=60)
    r3 = solve_level3(
        wall, N1=60, N2=60, dt=2000.0, t_end=1.0e7,
        T0=293.15, steady_tol=1e-7, save_every=100,
    )
    assert r3.steady_reached
    Tf = r3.T_final
    assert max(abs(Tf[i] - r2.T[i]) for i in range(len(Tf))) < 1e-3


def test_level4_reduces_to_level3():
    wall = make_wall(qv1=200.0)
    r3 = solve_level3(
        wall, N1=30, N2=30, dt=2000.0, t_end=1.0e7,
        T0=293.15, steady_tol=1e-7, save_every=100,
    )
    r4 = solve_level4(
        wall, N1=30, N2=30, Ny=6, dt=2000.0, t_end=1.0e7,
        T0=293.15, steady_tol=1e-7, save_every=100,
    )
    prof = r4.profile_x()
    Tf = r3.T_final
    # Sin gradiente vertical y mismo perfil que el modelo 1D.
    import numpy as np
    var_y = float((r4.T_final.max(axis=1) - r4.T_final.min(axis=1)).max())
    assert var_y < 1e-6
    assert max(abs(prof[i] - Tf[i]) for i in range(len(Tf))) < 5e-3


def test_convection_regime_selection():
    # Caso con Ra bajo -> laminar.
    fluid = Fluid(rho=1.2, cp=1007.0, lam=0.026, mu=1.8e-5, beta=1 / 300.0, Tg=300.0)
    res_lam = natural_convection_coefficient(fluid, 305.0, 0.1, 300.0)
    assert res_lam.regime == "laminar"
    assert res_lam.alpha > 0.0
    # Caso con Ra alto -> turbulento (placa grande, gran salto termico).
    res_turb = natural_convection_coefficient(fluid, 600.0, 5.0, 300.0)
    assert res_turb.Ra > 1e9
    assert res_turb.regime == "turbulento"


def test_convection_zero_dT():
    fluid = Fluid(rho=1.2, cp=1007.0, lam=0.026, mu=1.8e-5, beta=1 / 300.0, Tg=300.0)
    res = natural_convection_coefficient(fluid, 300.0, 1.0, 300.0)
    assert res.alpha == 0.0
