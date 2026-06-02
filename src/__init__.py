# Simulator for the Sabatier reaction. Currently one stage only.

import math
from dataclasses import dataclass, replace
from typing import Optional

import matplotlib.pyplot as plt

R = 8.31446
reaction_step = 0.00001


@dataclass
class ReactionQuantity:
    co2: float
    h2: float
    ch4: float
    h2o: float
    units: Optional[str]


@dataclass
class State:
    n: ReactionQuantity
    t: float
    pressure: float
    # volume: float


@dataclass
class History:
    co2: list[float]
    h2: list[float]
    ch4: list[float]
    h2o: list[float]
    t: list[float]
    k: list[float]
    q: list[float]
    pressure: list[float]


def calculate_k(k_stp, delta_h, t, t_standard):
    return k_stp * math.exp(-delta_h / R * ((1 / t) - (1 / t_standard)))


def calculate_q(co2_pp: float, h2_pp: float, ch4_pp, h2o_pp) -> float:
    # Important: the formula requires conversion to bar.
    return (
        (ch4_pp / 100_000)
        * ((h2o_pp / 100_000) ** 2)
        / ((co2_pp / 100_000) * ((h2_pp / 100_000) ** 4))
    )


def calculate_pp_constant_pressure(
    n: ReactionQuantity, total_pressure_pa: float
) -> ReactionQuantity:
    assert n.units == "mol"
    total_mol = n.co2 + n.h2 + n.ch4 + n.h2o
    return ReactionQuantity(
        co2=total_pressure_pa * (n.co2 / total_mol),
        h2=total_pressure_pa * (n.h2 / total_mol),
        ch4=total_pressure_pa * (n.ch4 / total_mol),
        h2o=total_pressure_pa * (n.h2o / total_mol),
        units="Pa",
    )


def calculate_latent_heat_condensation(t: float) -> float:
    # J/mol
    t_c = t - 273.15
    return (45.0 - 0.043 * t_c) * 1000


def assert_nearly(a, b):
    assert 0.009 < a / b < 1.001


def init_conditions(
    t_init: float, co2_pp_init: float, h2_pp_init: float, n_total: float
) -> State:
    co2_molar_fraction_init = co2_pp_init / (co2_pp_init + h2_pp_init)
    h2_molar_fraction_init = h2_pp_init / (co2_pp_init + h2_pp_init)
    co2_n_init = n_total * co2_molar_fraction_init
    h2_n_init = n_total * h2_molar_fraction_init
    # PV=nRT so V=(1 mol * R * t_init) / (init_co2_pp + init_h2_pp).
    assert_nearly(co2_n_init + h2_n_init, n_total)

    return State(
        n=ReactionQuantity(co2=co2_n_init, h2=h2_n_init, ch4=0, h2o=0, units="mol"),
        t=t_init,
        pressure=co2_pp_init + h2_pp_init,
    )


def calculate_saturation_pressure(t: float) -> float:
    # parameters for mmHg, need to convert to Pa at the end
    a = 8.07131
    b = 1730.63
    c = 233.426
    t_celsius = t - 273.15

    result_mm_hg = 10 ** (a - (b / (c + t_celsius)))
    return result_mm_hg * 133.322


def simulate_one_round(
    state: State,
    history: History,
    is_heating: bool,
    cooling_target_t: Optional[float] = None,
) -> State:
    if not is_heating:
        assert cooling_target_t is not None

    delta_h = -165000  # J/mol
    k_std = 10**23
    t_standard = 298

    # Heat capacities are in J/(K mol) at 700 K. They get about 10% higher as we go up to 1000 deg K.
    co2_cp = (
        49.57  # https://webbook.nist.gov/cgi/cbook.cgi?ID=C124389&Type=JANAFG&Table=on
    )
    h2o_cp = 37.490  # https://webbook.nist.gov/cgi/cbook.cgi?ID=C7732185&Mask=1F&Type=JANAFG&Plot=on#JANAFG
    ch4_cp = 58.60  # https://webbook.nist.gov/cgi/cbook.cgi?ID=C74828&Mask=1
    h2_cp = (
        29.44  # https://webbook.nist.gov/cgi/cbook.cgi?ID=C1333740&Type=JANAFG&Plot=on
    )

    result = State(
        n=replace(state.n),
        t=state.t,
        pressure=state.pressure,
    )
    i = 0
    while True:
        i += 1
        history.t.append(result.t)
        history.co2.append(result.n.co2)
        history.h2.append(result.n.h2)
        history.ch4.append(result.n.ch4)
        history.h2o.append(result.n.h2o)
        k = calculate_k(k_std, delta_h, result.t, t_standard)
        history.k.append(math.log10(k))

        pp = calculate_pp_constant_pressure(result.n, result.pressure)
        assert pp.units == "Pa"
        q = calculate_q(pp.co2, pp.h2, pp.ch4, pp.h2o)
        history.q.append(math.log10(q) if q > 0 else None)
        history.pressure.append(pp.co2 + pp.h2 + pp.ch4 + pp.h2o)

        skip_reaction = False
        if q > k:  # equilibrium exceeded
            if is_heating:
                break
            else:
                # We're cooling, so we want to keep going. Don't step the
                # reaction forward, but do cool the mixture in this round.
                skip_reaction = True
        elif is_heating and result.t > 973:
            # From Claude:
            # Sabatier reactors typically use stainless steel for the reactor
            # body and tubing, with 316/316L stainless being common for
            # terrestrial industrial units, and Inconel or other nickel-based
            # superalloys used where higher temperatures or more demanding
            # conditions apply.
            # Inlet/active catalyst zones can see localized hotspots pushing
            # toward 600–700 °C depending on feed ratio, pressure, and
            # cooling, which is part of why 316 stainless (good to roughly
            # 800–870 °C in continuous service) or nickel superalloys are
            # chosen with comfortable margin.
            break
        elif not is_heating and result.t < cooling_target_t:
            break
        elif result.t < 500:
            # Reaction proceeds extremely slowly below 500 K.
            skip_reaction = True

        # Do the transition
        n_new = replace(result.n)
        if not skip_reaction:
            n_new.co2 -= reaction_step
            n_new.h2 -= 4 * reaction_step
            n_new.ch4 += reaction_step
            n_new.h2o += 2 * reaction_step

            if n_new.co2 < 0 or n_new.h2 < 0:
                break

        heat_change = -delta_h * reaction_step
        # Using pre-transition molar quantities; shouldn't matter much
        # thermal_mass_mixture units: (mol) * (J/(K mol)) = J/K
        thermal_mass_mixture = (
            result.n.co2 * co2_cp
            + result.n.h2 * h2_cp
            + result.n.ch4 * ch4_cp
            + result.n.h2o * h2o_cp
        )
        # t_change units: J / (J/K) = K
        t_change = heat_change / thermal_mass_mixture
        # print(f"{heat_change=:.2f} {t_change=:.2f}")
        # TOTALLY ARBITRARY GUESS: A cooling system in the midst of the
        # catalyst that counteracts about half of the heating. This doesn't
        # seem too ridiculous, honestly, given that (a) we need to account for
        # "pipeline-grade outputs" somehow, and (b) the reactor seems quite
        # compact, meaning that it shouldn't be too hard to pipe coolant all
        # over.
        if is_heating:
            t_change *= 0.5
            t_new = result.t + t_change
        else:
            # TOTALLY ARBITRARY GUESS: assume that cooling happens about twice
            # as quickly as heating.
            t_new = result.t - t_change * (2 if skip_reaction else 1)

        # Condense out water, again using old quantities
        non_h2o_n = result.n.ch4 + result.n.h2 + result.n.co2
        saturation_pressure = calculate_saturation_pressure(result.t)
        h2o_max_n = (
            non_h2o_n * saturation_pressure / (result.pressure - saturation_pressure)
        )
        if saturation_pressure >= result.pressure:
            # such as at very high temperatures.
            h2o_max_n = math.inf
        if h2o_max_n < result.n.h2o:
            condensed_n = result.n.h2o - h2o_max_n
            latent_heat_released = condensed_n * calculate_latent_heat_condensation(
                result.t
            )
            n_new.h2o = h2o_max_n
            thermal_mass_remaining = (
                n_new.co2 * co2_cp
                + n_new.h2 * h2_cp
                + n_new.ch4 * ch4_cp
                + n_new.h2o * h2o_cp
            )
            t_new += latent_heat_released / thermal_mass_remaining

        result.t = t_new
        result.n = n_new

    return result


def do_simulation(t_init: float, co2_pp_init: float, h2_pp_init: float):
    # The model, which is not realistic, imagines the following setup.
    # The first stage takes place in a big sealed chamber. Once the first stage
    # is complete, a valve is opened into a condenser, which is a long chilled
    # tube that collects and diverts liquid water. The condenser opens into the
    # second stage chamber, which is identical to the first.
    #
    # In reality, it's more likely for each simulation to be

    # all calculations in m-kg-s system with unprefixed units
    # According to Claude, it's most convenient to assume some total molar quantity and volume.
    # Let's assume initial n_total as 1 mol.
    conditions_init = init_conditions(t_init, co2_pp_init, h2_pp_init, 1)

    pp = calculate_pp_constant_pressure(conditions_init.n, conditions_init.pressure)
    print(f"Starting pressure: {pp.co2 + pp.h2 + pp.ch4 + pp.h2o} Pa")
    history = History(co2=[], h2=[], ch4=[], h2o=[], t=[], k=[], q=[], pressure=[])
    state = simulate_one_round(conditions_init, history, is_heating=True)

    print(f"{state.n=}")
    print(f"{state.t=}")
    pp = calculate_pp_constant_pressure(state.n, state.pressure)
    print(f"Total pressure: {pp.co2 + pp.h2 + pp.ch4 + pp.h2o} Pa")

    wet_ratio_in = state.n.h2o / (state.n.ch4 + state.n.h2 + state.n.co2)
    # Get the temperature down enough to where half the water precipitates out
    desired_water_removal_fraction = 0.90
    pressure = 150_000  # 1.5 atm-ish
    pressure_mm_hg = pressure / 133.3
    wet_ratio_out = (1 - desired_water_removal_fraction) * wet_ratio_in
    print(f"{wet_ratio_in=}, {wet_ratio_out=}")
    a = 8.07131
    b = 1730.63
    c = 233.426
    cooling_target_t_c = (
        b / (a - math.log10(pressure_mm_hg * wet_ratio_out / (1 + wet_ratio_out))) - c
    )
    cooling_target_t = cooling_target_t_c + 273.15
    print(f"{cooling_target_t_c=}")

    state = simulate_one_round(
        state, history, is_heating=False, cooling_target_t=cooling_target_t
    )
    # Assume the water drops out all at once, for ease of calculation.
    # TODO: I think this is actually a big deal if we cool it more aggressively
    print(f"{state.n=}")
    print(f"{state.t=}")

    # Mixture is reheated to proceed quickly again.
    state.t = 673

    final_state = simulate_one_round(state, history, is_heating=True)

    print(f"{final_state.n.ch4=}")
    dry_gas_purity = final_state.n.ch4 / (
        final_state.n.ch4 + final_state.n.h2 + final_state.n.co2
    )
    print(f"{dry_gas_purity=}")

    fig, ((ax1, ax2_k), (ax3, ax4)) = plt.subplots(2, 2, layout="constrained")
    ax1.plot(history.ch4, color="C0", label="CH4")
    ax1.plot(history.h2o, color="C2", label="H2O")
    ax1.plot(history.h2, color="C1", label="H2")
    ax1.plot(history.co2, color="C3", label="CO2")
    ax1.legend()
    ax1.set_title("mol CH4")
    ax1.axhline(y=0.20, color="gray", linestyle="--")

    ax2_k.plot(history.k)
    ax2_k.set_title("log10 K_eq")
    ax2_k.plot(range(len(history.q)), history.q, "C1")

    ax3.plot(history.t)
    ax3.set_title("T (K)")

    ax4.plot(history.pressure)
    ax4.set_title("Pressure (Pa)")

    plt.show()


if __name__ == "__main__":
    do_simulation(673, 40_000, 160_000)
