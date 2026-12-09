"""Series hybrid electric vehicle (engine-generator + battery) model.

Power flow at the DC bus every second:
    P_demand = P_gen + P_batt
P_gen  >= 0  comes from the engine-generator unit (burns fuel)
P_batt  > 0  discharges the battery, < 0 charges it (including regenerative braking)

The strategy (the EMS) chooses P_gen; the battery covers the rest.
All parameters are generic, textbook-level values for a compact car.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LHV_PETROL = 42.6e6  # J/kg, lower heating value of petrol
RHO_PETROL = 0.745   # kg/L


@dataclass(frozen=True)
class Vehicle:
    mass: float = 1500.0          # kg incl. driver
    cd: float = 0.30              # drag coefficient
    area: float = 2.2             # frontal area m^2
    crr: float = 0.010            # rolling resistance
    rho_air: float = 1.2          # kg/m^3
    g: float = 9.81
    eta_drive: float = 0.88       # battery/bus -> wheel (motor + inverter + gear)
    eta_regen: float = 0.70       # wheel -> bus when braking
    p_regen_max: float = 30e3     # W, maximum recuperation power

    def demand_power(self, v: np.ndarray, dt: float = 1.0) -> np.ndarray:
        """Electrical power the bus must deliver at each step (W). Uses mean speed and
        acceleration of each 1 s interval, so it has len(v) - 1 entries."""
        v_mid = 0.5 * (v[1:] + v[:-1])
        a = np.diff(v) / dt
        f = (self.mass * a
             + 0.5 * self.rho_air * self.cd * self.area * v_mid ** 2
             + self.crr * self.mass * self.g * (v_mid > 0.1))
        p_wheel = f * v_mid
        return np.where(p_wheel >= 0, p_wheel / self.eta_drive,
                        np.maximum(p_wheel * self.eta_regen, -self.p_regen_max))


@dataclass(frozen=True)
class Battery:
    capacity_ah: float = 6.5      # Ah   (about 1.5 kWh, a typical full-hybrid pack)
    v_oc_nom: float = 230.0       # V    open-circuit voltage at SOC 0.6
    r_int: float = 0.30           # Ohm  internal resistance
    p_max: float = 30e3           # W    max charge / discharge power
    soc_min: float = 0.40
    soc_max: float = 0.80

    @property
    def energy_j(self) -> float:
        return self.capacity_ah * 3600 * self.v_oc_nom

    def v_oc(self, soc):
        # gently rising open-circuit voltage with SOC (+-5 % over the window)
        return self.v_oc_nom * (1 + 0.25 * (soc - 0.6))

    def step(self, soc, p_batt, dt: float = 1.0):
        """Internal-resistance (Rint) model. Returns (new_soc, feasible).
        Works element-wise on numpy arrays."""
        voc = self.v_oc(soc)
        disc = voc ** 2 - 4 * self.r_int * p_batt
        feasible = (disc >= 0) & (np.abs(p_batt) <= self.p_max)
        current = (voc - np.sqrt(np.maximum(disc, 0))) / (2 * self.r_int)
        new_soc = soc - current * dt / (self.capacity_ah * 3600)
        feasible &= (new_soc >= self.soc_min - 1e-9) & (new_soc <= self.soc_max + 1e-9)
        return new_soc, feasible


@dataclass(frozen=True)
class Generator:
    p_max: float = 50e3           # W electrical
    p_best: float = 28e3          # W, point of best efficiency
    eta_best: float = 0.34        # engine + generator efficiency at best point
    eta_min: float = 0.12
    idle_fuel: float = 0.15       # g/s, extra fuel whenever the engine runs

    def efficiency(self, p):
        x = (p - self.p_best) / self.p_best
        return np.clip(self.eta_best - 0.16 * x ** 2, self.eta_min, None)

    def fuel_rate(self, p):
        """Fuel mass flow in g/s for electrical output p (W). Engine off when p == 0."""
        p = np.asarray(p, dtype=float)
        on = p > 1.0
        rate = p / (self.efficiency(p) * LHV_PETROL) * 1000.0 + self.idle_fuel
        return np.where(on, rate, 0.0)


@dataclass(frozen=True)
class Powertrain:
    vehicle: Vehicle = Vehicle()
    battery: Battery = Battery()
    generator: Generator = Generator()

    def curtail_regen(self, p_dem, soc, dt: float = 1.0):
        """When braking and the battery cannot take all the energy (full or power-limited),
        the friction brakes take the rest. Returns the electrical demand actually seen."""
        if p_dem >= 0:
            return p_dem
        b = self.battery
        cand = np.linspace(p_dem, 0.0, 301)  # from full regen to no regen
        _, ok = b.step(np.full_like(cand, soc), cand, dt)
        return float(cand[ok][0]) if ok.any() else 0.0

    def feasible_gen(self, p_dem, soc, p_gen, dt: float = 1.0):
        """Safety layer used by every strategy: move a requested P_gen to the nearest
        value that keeps the battery within its power and SOC limits."""
        b = self.battery
        p_gen = float(np.clip(p_gen, 0.0, self.generator.p_max))
        _, ok = b.step(soc, p_dem - p_gen, dt)
        if ok:
            return p_gen
        candidates = np.linspace(0.0, self.generator.p_max, 501)
        _, oks = b.step(np.full_like(candidates, soc), p_dem - candidates, dt)
        if oks.any():
            return float(candidates[oks][np.argmin(np.abs(candidates[oks] - p_gen))])
        # nothing feasible: pick the value that keeps SOC closest to its window
        new, _ = b.step(np.full_like(candidates, soc), p_dem - candidates, dt)
        dist = np.maximum(b.soc_min - new, 0) + np.maximum(new - b.soc_max, 0)
        return float(candidates[np.argmin(dist)])
