# Simulator for the Sabatier reaction. Currently one stage only.

import math
from dataclasses import dataclass
from typing import Optional

import matplotlib.pyplot as plt

R = 8.31446


@dataclass
class ReactionQuantity:
    co2: float
    h2: float
    ch4: float
    h2o: float
    units: Optional[str]


@dataclass
class State:
    reaction_quantity: ReactionQuantity
    temperature: float
    volume: float


def calculate_k(k_stp, delta_h, t, t_standard):
    return k_stp * math.exp(
        -delta_h / R * ((1 / t) - (1/t_standard))
    )

def calculate_q(co2_pp: float, h2_pp: float, ch4_pp, h2o_pp) -> float:
    # Convert all pressures to bar.

    return (ch4_pp/100_000) * ((h2o_pp/100_000) ** 2) / ((co2_pp/100_000) * ((h2_pp/100_000) ** 4))


def calculate_pp(n: ReactionQuantity, volume: float, t: float) -> ReactionQuantity:
    assert(n.units == "mol")
    return ReactionQuantity(
        co2=n.co2 * R * t / volume,
        h2=n.h2 * R * t / volume,
        ch4=n.ch4 * R * t / volume,
        h2o=n.h2o * R * t / volume,
        units="Pa"
    )


print(calculate_k(10 ** 23, -165000, 673, 298))


def assert_nearly(a, b):
    assert 0.009 < a / b < 1.001


def do_simulation(t_init: float, co2_pp_init: float, h2_pp_init: float):
    reaction_step = 0.00001
    # all calculations in m-kg-s system with unprefixed units

    # According to Claude, it's most convenient to assume some total molar quantity and volume.
    # Let's assume initial n_total as 1 mol.
    # PV=nRT so V=(1 mol * R * t_init) / (init_co2_pp + init_h2_pp).
    n = 1
    co2_molar_fraction_init = co2_pp_init / (co2_pp_init + h2_pp_init)
    h2_molar_fraction_init = h2_pp_init / (co2_pp_init + h2_pp_init)
    co2_n_init = n * co2_molar_fraction_init
    h2_n_init = n * h2_molar_fraction_init
    volume = (n * R * t_init) / (co2_pp_init + h2_pp_init)  # in m3
    assert_nearly(co2_n_init + h2_n_init, 1)

    delta_h = -165000  # J/mol
    k_stp = 10 ** 23
    t_standard = 298

    # Heat capacities are in J/(K mol) at 700 K. They get about 10% higher as we go up to 1000 deg K.
    co2_cp = 49.57  # https://webbook.nist.gov/cgi/cbook.cgi?ID=C124389&Type=JANAFG&Table=on
    h2o_cp = 37.490  # https://webbook.nist.gov/cgi/cbook.cgi?ID=C7732185&Mask=1F&Type=JANAFG&Plot=on#JANAFG
    ch4_cp = 58.60  # https://webbook.nist.gov/cgi/cbook.cgi?ID=C74828&Mask=1
    h2_cp = 29.44  # https://webbook.nist.gov/cgi/cbook.cgi?ID=C1333740&Type=JANAFG&Plot=on

    n = ReactionQuantity(
        co2=co2_n_init,
        h2=h2_n_init,
        ch4=0,
        h2o=0,
        units="mol"
    )
    print(f"{n=}")
    t = t_init

    ch4_n_out = []
    k_out = []
    t_out = []
    q_out = []

    i = 0
    for _ in range(100000):
        i += 1
        ch4_n_out.append(n.ch4)
        k = calculate_k(k_stp, delta_h, t, t_standard)
        k_out.append(math.log10(k))
        pp = calculate_pp(n, volume, t)
        assert(pp.units == "Pa")
        q = calculate_q(pp.co2, pp.h2, pp.ch4, pp.h2o)
        q_out.append(math.log10(q) if q > 0 else None)

        t_out.append(t)

        if q > k: # equilibrium exceeded
            break

        # Do the transition
        n_new = ReactionQuantity(
            co2=n.co2 - reaction_step,
            h2=n.h2 - 4 * reaction_step,
            ch4=n.ch4 + reaction_step,
            h2o=n.h2o + 2 * reaction_step,
            units=n.units
        )
        heat_change = -delta_h * reaction_step
        # Using pre-transition molar quantities; shouldn't matter much
        # thermal_mass_mixture units: (mol) * (J/(K mol)) = J/K
        thermal_mass_mixture = n.co2 * co2_cp + n.h2 * h2_cp + n.ch4 * ch4_cp + n.h2o * h2o_cp
        # t_change units: J / (J/K) = K
        t_change = heat_change / thermal_mass_mixture
        # print(f"{heat_change=:.2f} {t_change=:.2f}")
        t_new = t + t_change

        t = t_new
        n = n_new

    print(f"{n=}")
    print(f"{i=}, {k=}, {q=}, {t=}")

    fig, ((ax1, ax2_k), (ax3, ax4)) = plt.subplots(2, 2)
    ax1.plot(ch4_n_out)
    ax1.set_title("mol CH4")
    ax1.axhline(y=0.20, color="gray", linestyle="--")
    ax2_k.plot(k_out)
    ax2_k.set_title("log10 K_eq")
    ax2_k.plot(range(len(q_out)), q_out, "C1")

    ax3.plot(t_out)
    ax3.set_title("T (K)")
    ax4.plot(q_out)
    ax4.set_title("Q")
    plt.show()


if __name__ == '__main__':
    do_simulation(700, 200_000, 800_000)