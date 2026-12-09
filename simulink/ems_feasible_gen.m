function pg = ems_feasible_gen(p_dem, soc, p_req, P)
%EMS_FEASIBLE_GEN  Safety layer used by every strategy: move the requested
%   generator power to the nearest value that keeps the battery within limits.
pg = min(max(p_req, 0), P.pg_max);
[~, ok] = ems_battery_step(soc, p_dem - pg, P);
if ok
    return
end
cand = linspace(0, P.pg_max, 501);
best = -1; best_d = inf;
for i = 1:501
    [~, ok] = ems_battery_step(soc, p_dem - cand(i), P);
    if ok && abs(cand(i) - pg) < best_d
        best_d = abs(cand(i) - pg); best = cand(i);
    end
end
if best >= 0
    pg = best;
    return
end
% nothing feasible: keep SOC as close to its window as possible
best_d = inf;
for i = 1:501
    sn = ems_battery_step(soc, p_dem - cand(i), P);
    d = max(P.soc_min - sn, 0) + max(sn - P.soc_max, 0);
    if d < best_d
        best_d = d; best = cand(i);
    end
end
pg = best;
end
