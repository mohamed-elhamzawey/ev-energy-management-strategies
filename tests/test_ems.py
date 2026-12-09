import numpy as np
import pytest

from ems.cycles import distance_km, nedc
from ems.model import Powertrain
from ems.strategies import (FuzzyEMS, dynamic_programming, ecms, rule_based, simulate,
                            soc_corrected_fuel)

PT = Powertrain()


@pytest.fixture(scope="module")
def p_dem():
    return PT.vehicle.demand_power(nedc())


def test_nedc_matches_official_values():
    v = nedc()
    assert len(v) - 1 == 1180                     # 1180 s
    assert abs(distance_km(v) - 11.0) < 0.05      # ~11.0 km
    assert abs(v.max() * 3.6 - 120) < 1e-6        # top speed 120 km/h


def test_demand_power_signs():
    v = np.array([0.0, 10.0, 10.0, 0.0])          # accelerate, cruise, brake
    p = PT.vehicle.demand_power(v)
    assert p[0] > 0 and p[1] > 0 and p[2] < 0
    assert p[2] >= -PT.vehicle.p_regen_max


def test_battery_charge_and_discharge():
    soc = 0.6
    up, ok1 = PT.battery.step(soc, -10e3)          # charging
    down, ok2 = PT.battery.step(soc, 10e3)         # discharging
    assert ok1 and ok2 and up > soc > down
    # Rint losses: charging gains less than discharging loses for the same power
    assert (soc - down) > (up - soc)


def test_generator_off_uses_no_fuel():
    assert PT.generator.fuel_rate(0.0) == 0.0
    assert PT.generator.fuel_rate(28e3) > 0


def test_fuzzy_partial_membership_example_from_paper():
    """Paper example: SOC = 35 % belongs partly to 'Low' and partly to 'Medium'.
    Here the SOC axis is the 0.40-0.80 window, so use the matching point between the sets."""
    f = FuzzyEMS()
    mu_soc, _ = f.fuzzify(0.50, 0.0)
    assert 0 < mu_soc["Low"] < 1 and 0 < mu_soc["Medium"] < 1
    assert mu_soc["High"] == 0


@pytest.mark.parametrize("policy_factory", [lambda: rule_based(PT), lambda: FuzzyEMS(),
                                            lambda: ecms(PT, 2.5, 0.6, 10.0)])
def test_strategies_respect_battery_limits(p_dem, policy_factory):
    r = simulate(PT, p_dem, policy_factory(), "x")
    assert r.soc.min() >= PT.battery.soc_min - 1e-6
    assert r.soc.max() <= PT.battery.soc_max + 1e-6
    assert (r.p_gen >= 0).all() and (r.p_gen <= PT.generator.p_max + 1e-6).all()
    # power balance at the DC bus
    assert np.all(np.abs(r.p_gen + r.p_batt) < 40e3)


def test_dp_is_best(p_dem):
    """Dynamic Programming is the global optimum: no causal strategy may beat it
    (within the resolution of the DP grid)."""
    dp_policy, _ = dynamic_programming(PT, p_dem, n_soc=201)
    dp = soc_corrected_fuel(PT, simulate(PT, p_dem, dp_policy, "dp"))
    for pol in (rule_based(PT), FuzzyEMS(), ecms(PT, 2.5, 0.6, 10.0)):
        assert soc_corrected_fuel(PT, simulate(PT, p_dem, pol, "x")) >= dp * 0.995
