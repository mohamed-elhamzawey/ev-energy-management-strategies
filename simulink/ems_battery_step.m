function [soc_new, ok] = ems_battery_step(soc, pb, P)
%EMS_BATTERY_STEP  Internal-resistance battery model, one 1 s step.
%   pb > 0 discharges, pb < 0 charges. ok = false if limits are violated.
voc  = P.voc_nom * (1 + 0.25 * (soc - 0.6));
disc = voc^2 - 4 * P.r_int * pb;
I    = (voc - sqrt(max(disc, 0))) / (2 * P.r_int);
soc_new = soc - I / (P.cap_ah * 3600);
ok = (disc >= 0) && (abs(pb) <= P.pb_max) && ...
     (soc_new >= P.soc_min - 1e-9) && (soc_new <= P.soc_max + 1e-9);
end
