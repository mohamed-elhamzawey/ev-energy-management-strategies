"""Energy management strategies from the review paper, one per family.

Every strategy answers the same question each second:
    "How much power should the engine-generator deliver right now?"
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .model import LHV_PETROL, Powertrain


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
@dataclass
class Result:
    name: str
    soc: np.ndarray
    p_gen: np.ndarray
    p_batt: np.ndarray
    fuel_g: float
    compute_s: float
    extra: dict = field(default_factory=dict)


def simulate(pt: Powertrain, p_dem: np.ndarray, policy, name: str, soc0: float = 0.6,
             dt: float = 1.0, compute_s: float = 0.0) -> Result:
    """Run a policy(k, p_dem_k, soc) -> P_gen request through the powertrain."""
    n = len(p_dem)
    soc = np.empty(n + 1)
    soc[0] = soc0
    p_gen = np.empty(n)
    t0 = time.perf_counter()
    p_eff = np.empty(n)
    for k in range(n):
        p_eff[k] = pt.curtail_regen(p_dem[k], soc[k], dt)
        req = policy(k, p_eff[k], soc[k])
        p_gen[k] = pt.feasible_gen(p_eff[k], soc[k], req, dt)
        soc[k + 1], _ = pt.battery.step(soc[k], p_eff[k] - p_gen[k], dt)
    run_s = time.perf_counter() - t0
    fuel = float(np.sum(pt.generator.fuel_rate(p_gen)) * dt)
    return Result(name, soc, p_gen, p_eff - p_gen, fuel, compute_s + run_s)


def soc_corrected_fuel(pt: Powertrain, r: Result, eta_ref: float | None = None) -> float:
    """Fuel corrected to the same final SOC as the start (charge-sustaining comparison).
    The SOC difference is valued as fuel at the generator's best efficiency."""
    eta = eta_ref or pt.generator.eta_best
    d_energy = (r.soc[0] - r.soc[-1]) * pt.battery.energy_j  # J the battery 'lent'
    return r.fuel_g + d_energy / (eta * LHV_PETROL) * 1000.0


# ---------------------------------------------------------------------------
# 1. Rule-based (thermostat / on-off)
# ---------------------------------------------------------------------------
def rule_based(pt: Powertrain, soc_on=0.50, soc_off=0.70):
    """Engine starts when SOC < soc_on and stops when SOC > soc_off.
    While on, it runs at its best-efficiency point, or higher if the driver needs it."""
    state = {"on": False}
    g = pt.generator

    def policy(k, p_dem, soc):
        if soc < soc_on:
            state["on"] = True
        elif soc > soc_off:
            state["on"] = False
        if not state["on"]:
            return 0.0
        return max(g.p_best, p_dem)

    return policy


# ---------------------------------------------------------------------------
# 2. Fuzzy logic (Mamdani, centroid defuzzification)
# ---------------------------------------------------------------------------
def _tri(x, a, b, c):
    """Triangular membership; a == b or b == c gives a shoulder."""
    x = np.asarray(x, dtype=float)
    left = np.ones_like(x) if b == a else np.clip((x - a) / (b - a), 0, 1)
    right = np.ones_like(x) if c == b else np.clip((c - x) / (c - b), 0, 1)
    return np.minimum(left, right)


class FuzzyEMS:
    """Inputs: SOC (Low/Medium/High) and power demand (Low/Medium/High).
    Output: generator power (Zero/Low/Optimal/High). 9 rules, as in Table I of the paper."""

    SOC_SETS = {"Low": (0.40, 0.40, 0.55), "Medium": (0.45, 0.60, 0.75), "High": (0.65, 0.80, 0.80)}
    PDEM_SETS = {"Low": (-30e3, -30e3, 8e3), "Medium": (0.0, 12e3, 25e3), "High": (15e3, 40e3, 40e3)}
    OUT_SETS = {"Zero": (0.0, 0.0, 8e3), "Low": (2e3, 14e3, 24e3),
                "Optimal": (18e3, 28e3, 38e3), "High": (30e3, 50e3, 50e3)}
    RULES = {  # (SOC, Pdem) -> output
        ("Low", "Low"): "Optimal", ("Low", "Medium"): "Optimal", ("Low", "High"): "High",
        ("Medium", "Low"): "Zero", ("Medium", "Medium"): "Low", ("Medium", "High"): "Optimal",
        ("High", "Low"): "Zero", ("High", "Medium"): "Zero", ("High", "High"): "Zero",
    }

    def __init__(self, resolution: int = 201, off_threshold: float = 15e3):
        # Centroid defuzzification never returns exactly 0, so the engine would idle at a
        # very poor efficiency all the time. Below off_threshold the engine is switched off.
        self.off_threshold = off_threshold
        self.out_x = np.linspace(0, 50e3, resolution)
        self.out_mf = {k: _tri(self.out_x, *v) for k, v in self.OUT_SETS.items()}

    def fuzzify(self, soc, p_dem):
        mu_soc = {k: float(_tri(soc, *v)) for k, v in self.SOC_SETS.items()}
        mu_p = {k: float(_tri(np.clip(p_dem, -30e3, 40e3), *v)) for k, v in self.PDEM_SETS.items()}
        return mu_soc, mu_p

    def __call__(self, k, p_dem, soc):
        mu_soc, mu_p = self.fuzzify(soc, p_dem)
        agg = np.zeros_like(self.out_x)
        for (s, p), out in self.RULES.items():
            strength = min(mu_soc[s], mu_p[p])           # AND = min
            if strength > 0:
                agg = np.maximum(agg, np.minimum(strength, self.out_mf[out]))  # implication + aggregation
        if agg.sum() == 0:
            return 0.0
        p_gen = float((agg * self.out_x).sum() / agg.sum())  # centroid defuzzification
        return p_gen if p_gen >= self.off_threshold else 0.0


# ---------------------------------------------------------------------------
# 3. ECMS (Equivalent Consumption Minimization Strategy)
# ---------------------------------------------------------------------------
def ecms(pt: Powertrain, s: float, soc_ref: float = 0.6, kp: float = 0.0, n_grid: int = 101):
    """Each second choose P_gen minimizing  fuel(P_gen) + s * P_chem / LHV.
    P_chem is the chemical power taken from the battery (terminal power + internal losses).
    s is the equivalence factor: how much fuel one joule of battery energy is 'worth'.
    kp > 0 adds SOC feedback  s_eff = s - kp * (SOC - SOC_ref)  (adaptive ECMS)."""
    grid = np.linspace(0, pt.generator.p_max, n_grid)
    fuel = pt.generator.fuel_rate(grid)  # g/s
    b = pt.battery

    def policy(k, p_dem, soc):
        s_eff = s - kp * (soc - soc_ref)
        p_batt = p_dem - grid
        soc_v = np.full_like(grid, soc)
        new_soc, ok = b.step(soc_v, p_batt)
        p_chem = (soc - new_soc) * b.capacity_ah * 3600 * b.v_oc(soc)   # W over 1 s
        cost = fuel + s_eff * p_chem / LHV_PETROL * 1000.0
        cost = np.where(ok, cost, np.inf)
        if not np.isfinite(cost).any():
            return 0.0
        return float(grid[np.argmin(cost)])

    return policy


def tune_ecms(pt: Powertrain, p_dem, soc0=0.6, kp=0.0, lo=1.0, hi=6.0, iters=25):
    """Bisection on s so the run ends at the starting SOC (charge-sustaining).
    This needs the whole cycle in advance - exactly the limitation the paper mentions."""
    t0 = time.perf_counter()
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        r = simulate(pt, p_dem, ecms(pt, mid, soc0, kp), "tmp", soc0)
        if r.soc[-1] < soc0:   # battery drained -> battery energy too 'cheap' -> raise s
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi), time.perf_counter() - t0


# ---------------------------------------------------------------------------
# 4. Dynamic Programming (global optimum, needs the full cycle)
# ---------------------------------------------------------------------------
def dynamic_programming(pt: Powertrain, p_dem, soc0=0.6, soc_final=0.6,
                        n_soc=401, n_gen=51, dt=1.0):
    """Backward Bellman recursion on a SOC grid. Returns (policy, compute_seconds)."""
    t0 = time.perf_counter()
    b, g = pt.battery, pt.generator
    soc_grid = np.linspace(b.soc_min, b.soc_max, n_soc)
    gen_grid = np.linspace(0, g.p_max, n_gen)
    fuel_grid = g.fuel_rate(gen_grid)
    n = len(p_dem)
    big = 1e6

    # terminal cost: must end at (or above) soc_final; above is valued as stored fuel
    cost_to_go = np.where(soc_grid >= soc_final - 1e-9,
                          -(soc_grid - soc_final) * b.energy_j / (g.eta_best * LHV_PETROL) * 1000.0,
                          big)
    best_gen = np.zeros((n, n_soc))
    S, G = np.meshgrid(soc_grid, gen_grid, indexing="ij")          # n_soc x n_gen
    for k in range(n - 1, -1, -1):
        new_soc, ok = b.step(S, p_dem[k] - G, dt)
        future = np.interp(new_soc, soc_grid, cost_to_go)
        total = np.where(ok, fuel_grid[None, :] * dt + future, np.inf)
        idx = np.argmin(total, axis=1)
        best_gen[k] = gen_grid[idx]
        cost_to_go = np.minimum(total[np.arange(n_soc), idx], big)
    compute = time.perf_counter() - t0

    def policy(k, p_dem_k, soc):
        return float(np.interp(soc, soc_grid, best_gen[k]))

    return policy, compute


# ---------------------------------------------------------------------------
# 5. Reinforcement learning (tabular Q-learning)
# ---------------------------------------------------------------------------
class QLearningEMS:
    """State = (SOC bin, power-demand bin). Action = one of n_act generator power levels.
    Reward = -(fuel used) - SOC penalty, so the agent learns to save fuel while keeping
    the battery charged. Trained by repeatedly driving the training cycle."""

    def __init__(self, pt: Powertrain, n_soc=16, n_pdem=12, actions_kw=(0, 15, 20, 25, 30, 35, 40, 45, 50),
                 soc_penalty=20.0, seed=0):
        self.pt = pt
        self.soc_edges = np.linspace(pt.battery.soc_min, pt.battery.soc_max, n_soc + 1)[1:-1]
        self.p_edges = np.linspace(-20e3, 40e3, n_pdem + 1)[1:-1]
        self.actions = np.array(actions_kw, dtype=float) * 1e3
        n_act = len(self.actions)
        self.soc_penalty = soc_penalty
        self.q = np.zeros((n_soc, n_pdem, n_act))
        self.rng = np.random.default_rng(seed)
        self.train_seconds = 0.0
        self.history = []
        self.best_q = None
        self.best_fuel = np.inf

    def state(self, soc, p_dem):
        return int(np.digitize(soc, self.soc_edges)), int(np.digitize(p_dem, self.p_edges))

    def reward(self, p_gen, soc_next, soc_ref=0.6):
        fuel = float(self.pt.generator.fuel_rate(p_gen))
        return -fuel - self.soc_penalty * (soc_next - soc_ref) ** 2 * 100

    def train(self, p_dem, episodes=1500, soc0=0.6, alpha=0.1, gamma=0.98,
              eps_start=1.0, eps_end=0.02, eval_every=25):
        """Epsilon-greedy Q-learning. Every eval_every episodes the greedy policy is
        evaluated and the best Q-table is kept (model selection on the training cycle)."""
        t0 = time.perf_counter()
        pt = self.pt
        for ep in range(episodes):
            eps = eps_start + (eps_end - eps_start) * ep / max(episodes - 1, 1)
            soc = soc0 + self.rng.uniform(-0.05, 0.05)
            s = self.state(soc, p_dem[0])
            for k in range(len(p_dem)):
                a = self.rng.integers(len(self.actions)) if self.rng.random() < eps \
                    else int(np.argmax(self.q[s]))
                p_gen = pt.feasible_gen(p_dem[k], soc, self.actions[a])
                soc_next, _ = pt.battery.step(soc, p_dem[k] - p_gen)
                r = self.reward(p_gen, soc_next)
                s_next = self.state(soc_next, p_dem[min(k + 1, len(p_dem) - 1)])
                target = r + gamma * np.max(self.q[s_next]) * (k < len(p_dem) - 1)
                self.q[s][a] += alpha * (target - self.q[s][a])
                s, soc = s_next, soc_next
            if ep % eval_every == 0 or ep == episodes - 1:
                res = simulate(pt, p_dem, self.policy(), "eval", soc0)
                f = soc_corrected_fuel(pt, res)
                self.history.append((ep, f))
                if f < self.best_fuel:
                    self.best_fuel, self.best_q = f, self.q.copy()
        if self.best_q is not None:
            self.q = self.best_q
        self.train_seconds = time.perf_counter() - t0
        return self

    def policy(self):
        def act(k, p_dem, soc):
            return float(self.actions[int(np.argmax(self.q[self.state(soc, p_dem)]))])
        return act
