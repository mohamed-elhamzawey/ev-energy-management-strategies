function pg = ems_ecms(p_dem, soc, s_eff, P)
%EMS_ECMS  Choose P_gen minimizing  fuel(P_gen) + s * P_chem / LHV.
grid = linspace(0, P.pg_max, 101);
voc  = P.voc_nom * (1 + 0.25 * (soc - 0.6));
pg = 0; best = inf;
for i = 1:101
    [sn, ok] = ems_battery_step(soc, p_dem - grid(i), P);
    if ok
        p_chem = (soc - sn) * P.cap_ah * 3600 * voc;
        c = ems_fuel_rate(grid(i), P) + s_eff * p_chem / P.LHV * 1000;
        if c < best
            best = c; pg = grid(i);
        end
    end
end
end
