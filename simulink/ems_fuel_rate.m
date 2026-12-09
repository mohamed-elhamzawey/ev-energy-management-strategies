function r = ems_fuel_rate(p, P)
%EMS_FUEL_RATE  Fuel mass flow (g/s) of the engine-generator for electrical power p (W).
if p <= 1
    r = 0;
else
    x   = (p - P.p_best) / P.p_best;
    eta = max(P.eta_best - 0.16 * x^2, P.eta_min);
    r   = p / (eta * P.LHV) * 1000 + P.idle_fuel;
end
end
