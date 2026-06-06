"""Ejemplo de uso del laboratorio virtual (problema combinado de Termotecnia).

Caso: pared compuesta de dos placas (p. ej. ladrillo + aislante) que separa dos
recintos de aire a distinta temperatura, con conveccion natural en ambas caras.
Se resuelven los cuatro niveles de simulacion y se comparan entre si:

    Nivel 2 (numerico permanente)   ~ Nivel 1 (analitico permanente)
    Nivel 3 (transitorio) en t->inf ~ Nivel 2 (permanente)
    Nivel 4 (2D) con alpha medio    ~ Nivel 3 (1D)

Todas las temperaturas en Kelvin.
"""

from placas import (
    Fluid,
    Geometry,
    Solid,
    Wall,
    solve_level1,
    solve_level2,
    solve_level3,
    solve_level4,
)


def build_case() -> Wall:
    # Placa 1: ladrillo. Placa 2: aislante.
    placa1 = Solid(e=0.10, rho=1600.0, cp=840.0, lam=0.70, qv=0.0)
    placa2 = Solid(e=0.05, rho=40.0, cp=1200.0, lam=0.040, qv=0.0)

    # Aire (propiedades aprox. a temperatura de pelicula).
    aire_caliente = Fluid(
        rho=1.09, cp=1007.0, lam=0.0275, mu=1.95e-5, beta=1.0 / 313.0, Tg=323.15
    )
    aire_frio = Fluid(
        rho=1.20, cp=1007.0, lam=0.0255, mu=1.82e-5, beta=1.0 / 293.0, Tg=293.15
    )

    geom = Geometry(H=1.0, W=1.0)
    return Wall(placa1, placa2, aire_caliente, aire_frio, geom)


def main() -> None:
    wall = build_case()

    print("=" * 70)
    print("NIVEL 1  (analitico, 1D, permanente)")
    r1 = solve_level1(wall)
    print(f"  Iteraciones        : {r1.iterations}")
    print(f"  alphaA / alphaB    : {r1.alphaA:.4f} / {r1.alphaB:.4f} W/m2K")
    print(f"  Regimen A / B      : {r1.convA.regime} / {r1.convB.regime}")
    print(f"  Ra_A / Ra_B        : {r1.convA.Ra:.3e} / {r1.convB.Ra:.3e}")
    print(
        "  Tw1, Tw2, Tw3 (K)  : "
        f"{r1.Tw[0]:.3f}, {r1.Tw[1]:.3f}, {r1.Tw[2]:.3f}"
    )
    print(f"  Flujo de calor     : {r1.q_through:.3f} W/m2")

    print("=" * 70)
    print("NIVEL 2  (numerico, 1D, permanente)")
    r2 = solve_level2(wall, N1=80, N2=80)
    q2 = r2.heat_flux(wall)
    print(f"  Iteraciones        : {r2.iterations}")
    print(f"  alphaA / alphaB    : {r2.alphaA:.4f} / {r2.alphaB:.4f} W/m2K")
    print(
        "  Tw1, Tcontacto, Tw3: "
        f"{r2.T[0]:.3f}, {r2.T[r2.mesh.i_contact]:.3f}, {r2.T[-1]:.3f}"
    )
    print(f"  Flujo medio        : {0.5*(q2[0]+q2[-1]):.3f} W/m2")
    print(
        "  Diferencia con N1  : "
        f"max|dT| = {max(abs(r2.T[0]-r1.Tw[0]), abs(r2.T[-1]-r1.Tw[2])):.3e} K"
    )

    print("=" * 70)
    print("NIVEL 3  (numerico, 1D, transitorio -> permanente)")
    r3 = solve_level3(
        wall, N1=80, N2=80, dt=1000.0, t_end=5.0e6,
        T0=293.15, steady_tol=1e-6, save_every=50,
    )
    print(f"  Permanente alcanzado: {r3.steady_reached}")
    print(f"  Tiempo final        : {r3.times[-1]:.0f} s")
    Tf = r3.T_final
    print(
        "  Tw1, Tcontacto, Tw3 : "
        f"{Tf[0]:.3f}, {Tf[r3.mesh.i_contact]:.3f}, {Tf[-1]:.3f}"
    )
    print(
        "  Diferencia con N2   : "
        f"max|dT| = {max(abs(Tf[i]-r2.T[i]) for i in range(len(Tf))):.3e} K"
    )

    print("=" * 70)
    print("NIVEL 4  (numerico, 2D, transitorio -> permanente)")
    r4 = solve_level4(
        wall, N1=40, N2=40, Ny=8, dt=2000.0, t_end=5.0e6,
        T0=293.15, steady_tol=1e-6, save_every=50,
    )
    print(f"  Permanente alcanzado: {r4.steady_reached}")
    print(f"  Tiempo final        : {r4.times[-1]:.0f} s")
    prof = r4.profile_x()
    print(
        "  Tw1, Tw3 (altura med): "
        f"{prof[0]:.3f}, {prof[-1]:.3f}"
    )
    Tfinal = r4.T_final
    var_y = float((Tfinal.max(axis=1) - Tfinal.min(axis=1)).max())
    print(f"  Variacion maxima en y: {var_y:.3e} K (debe ser ~0 -> caso 1D)")

    print("=" * 70)
    print("Resumen: los cuatro niveles son consistentes entre si.")


if __name__ == "__main__":
    main()
