# Energy Management Strategies for Electrified Vehicles – Review + Simulation Study

![tests](../../actions/workflows/tests.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)

**Part 1 – Review paper.** [*Energy Management Strategies in Electric Vehicles: A State-of-the-Art Review*](paper/EMS_review_paper.pdf)
(M. Elhamzawy, Technische Hochschule Ingolstadt, 2026, 8 pages, IEEE format) and the
[presentation slides](paper/EMS_presentation.pptx). The paper classifies EMS methods into
**rule-based** (deterministic rules, fuzzy logic), **optimization-based** (DP, ECMS, MPC) and
**learning-based** (RL, DRL), and compares their performance, adaptability and real-time feasibility.

**Part 2 – Simulation study (this code).** The review's claims come from the literature. To check
them myself, I implemented one strategy from each family in Python and ran them all on the **same
vehicle model and the same driving cycle (NEDC)**.

---

## Results

Series hybrid (engine-generator + 1.5 kWh battery), NEDC (1180 s, 11.0 km), start SOC 0.6.
Fuel is **SOC-corrected**, so strategies that end with a fuller or emptier battery are compared fairly.

| Strategy | Family | Fuel [L/100 km] | vs. optimum | Needs future knowledge? | Offline computation |
|---|---|---|---|---|---|
| Dynamic Programming | Optimization | **4.05** | optimum | yes – whole cycle | 0.34 s |
| ECMS, factor tuned for this cycle | Optimization | 4.05 | +0.0 % | yes – to tune *s* | 0.70 s |
| Adaptive ECMS (SOC feedback) | Optimization | 4.11 | +1.4 % | no | – |
| Q-learning | Learning | 4.25 | +4.9 % | training on the cycle | 89 s (1 500 training laps) |
| Fuzzy logic (9 rules) | Rule-based | 4.46 | +10.0 % | no | – |
| Thermostat (on/off) | Rule-based | 4.49 | +10.8 % | no | – |

<p align="center">
  <img src="results/fuel_comparison.png" width="70%">
</p>
<p align="center">
  <img src="results/soc_trajectories.png" width="85%">
</p>

Full numbers: [`results/summary.csv`](results/summary.csv) · run settings: [`results/run_info.json`](results/run_info.json)

## What the simulation confirms (and adds) to the review

| Claim in the review | Simulation result |
|---|---|
| Rule-based: simple and real-time, but not optimal | ✔ Fastest decisions (≈ 0.01 ms per step) but **≈ 11 % more fuel** than the optimum |
| Fuzzy logic gives smoother decisions; performance depends on the membership functions and rules | ✔ Only slightly better than on/off (+10.0 %). Found a practical pitfall: centroid defuzzification never returns exactly zero, so the engine idles at very poor efficiency – it needed an engine-off threshold to be usable |
| DP gives the global optimum but needs the full driving cycle → benchmark only | ✔ Used as the reference. In this small model (one state: SOC) it computes in under a second; the cost grows exponentially with more states (e.g. adding engine temperature or gear) |
| ECMS is near-optimal and real-time capable, but strongly depends on the equivalence factor | ✔ With the factor tuned for this cycle (*s* = 3.20) it **matches DP**. But *s* = 3.1 ends at SOC 0.53 and *s* = 3.3 at SOC 0.79 – a **±3 % change in *s* flips the battery from draining to overcharging** ([plot](results/ecms_sensitivity.png)). Adding SOC feedback (adaptive ECMS) removes the need to know the cycle and still reaches **within 1.4 %** |
| RL adapts and learns from experience, but needs a lot of data and training | ✔ Learned a policy **4.9 %** above optimum after 1 500 training laps (~90 s) – better than the rule-based methods, worse than ECMS. It was trained and tested on the same cycle, so this is a best case ([training curve](results/qlearning_training.png)) |

**Main takeaway:** in this setup, **adaptive ECMS** gives the best trade-off – almost optimal fuel use,
no knowledge of the future, no training and very low computation. Rule-based methods are simple but
cost about 10 % fuel; learning-based methods are promising but need training data and do not yet beat
a well-designed ECMS on a known cycle.

## Model

| Part | Model | Main parameters |
|---|---|---|
| Vehicle | longitudinal dynamics: inertia + aerodynamic drag + rolling resistance | 1 500 kg, c<sub>d</sub> = 0.30, A = 2.2 m², c<sub>rr</sub> = 0.010 |
| Drive / regeneration | constant efficiencies, regenerative braking limited, friction brakes take the rest | η<sub>drive</sub> = 0.88, η<sub>regen</sub> = 0.70, max 30 kW |
| Battery | internal-resistance (R<sub>int</sub>) model, SOC window 0.4–0.8 | 6.5 Ah, 230 V, 0.30 Ω, ±30 kW (≈ 1.5 kWh) |
| Engine-generator | efficiency curve with best point at 28 kW, idle fuel while running | 50 kW max, η<sub>max</sub> = 34 % |
| Cycle | NEDC rebuilt from the official segment table | 1 180 s, 11.0 km, max 120 km/h |

At every second the EMS decides the generator power P<sub>gen</sub>; the battery supplies the rest:
P<sub>demand</sub> = P<sub>gen</sub> + P<sub>battery</sub>.

**Simplifications** (it is a strategy comparison, not a validated vehicle model): generic parameters
instead of a specific car, no thermal effects, no battery ageing, no engine start/stop dynamics,
one driving cycle. All strategies share the same model, so the *comparison* is fair even though the
absolute L/100 km values are approximate.

## Strategies implemented ([`ems/strategies.py`](ems/strategies.py))

1. **Thermostat rule-based** – engine on below SOC 0.50, off above 0.70; runs at its best point.
2. **Fuzzy logic (Mamdani)** – inputs SOC and power demand (Low/Medium/High), 9 rules, centroid defuzzification.
3. **ECMS** – each second minimises *fuel + s · battery energy*; *s* tuned by bisection so the cycle ends at the start SOC.
4. **Adaptive ECMS** – same, with *s* corrected online by the SOC error (no cycle knowledge).
5. **Dynamic Programming** – backward Bellman recursion on a 401-point SOC grid.
6. **Q-learning** – tabular, state = (SOC, power demand), 9 generator power levels, reward = −fuel − SOC penalty.

## Run it

```bash
pip install -r requirements.txt
python run_experiments.py          # ~2 min, writes results/ (tables + plots)
pytest -v                          # unit tests (cycle, model, limits, DP optimality)
```

## Repository structure

```
paper/            review paper (PDF) and presentation slides
ems/
├── cycles.py     NEDC driving cycle
├── model.py      vehicle, battery, engine-generator models
└── strategies.py rule-based, fuzzy, ECMS, adaptive ECMS, DP, Q-learning + simulator
run_experiments.py
results/          tables (CSV) and plots
tests/            unit tests (run in CI)
```

## Next steps

- Real driving data (WLTP, own GPS logs) and testing the learned policy on a *different* cycle than it was trained on.
- Deep Q-network instead of a table; MPC with speed prediction.
- A battery-ageing term in the cost function.

*Author: Mohamed Elhamzawy – M.Sc. Automotive Engineering, THI.*
