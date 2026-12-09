function p_eff = ems_curtail_regen(p_dem, soc, P)
%EMS_CURTAIL_REGEN  When braking and the battery cannot take all the energy,
%   the friction brakes take the rest.
if p_dem >= 0
    p_eff = p_dem;
    return
end
cand = linspace(p_dem, 0, 301);
p_eff = 0;
for i = 1:301
    [~, ok] = ems_battery_step(soc, cand(i), P);
    if ok
        p_eff = cand(i);
        return
    end
end
end
