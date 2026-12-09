%RUN_SIMULINK_COMPARISON  Build the Simulink model, run four strategies on the NEDC
%   and compare the results with the Python implementation.
%
%   Run in MATLAB from this folder:   run_simulink_comparison

clear; clc;
here = fileparts(mfilename('fullpath'));
cd(here); addpath(here);
P = ems_params();

% ---------------- Driving cycle ----------------
v    = ems_nedc();
vmid = 0.5 * (v(2:end) + v(1:end-1));
acc  = diff(v);
t    = (0:numel(vmid) - 1)';
km   = trapz(v) / 1000;
fprintf('NEDC: %d s, %.3f km\n', numel(vmid), km);

mdl = build_ems_model();

% ---------------- Strategies ----------------
names = {'Rule-based', 'Fuzzy logic', 'Adaptive ECMS', 'ECMS (tuned)'};
E_batt = P.cap_ah * 3600 * P.voc_nom;
corr = @(r) r.fuel + (P.soc0 - r.soc_end) * E_batt / (P.eta_best * P.LHV) * 1000;

R = struct([]);
R = [R, run_one(mdl, t, vmid, acc, 1, 0, 0, P)];
R = [R, run_one(mdl, t, vmid, acc, 2, 0, 0, P)];
R = [R, run_one(mdl, t, vmid, acc, 3, 2.5, 10, P)];

% ECMS: tune the equivalence factor by bisection so the cycle ends at the start SOC
lo = 1; hi = 6; tic;
for it = 1:25
    s = 0.5 * (lo + hi);
    r = run_one(mdl, t, vmid, acc, 3, s, 0, P);
    if r.soc_end < P.soc0, lo = s; else, hi = s; end
end
s_opt = 0.5 * (lo + hi); t_tune = toc;
R = [R, run_one(mdl, t, vmid, acc, 3, s_opt, 0, P)];
fprintf('Tuned ECMS factor s = %.4f (%.1f s)\n', s_opt, t_tune);

% ---------------- Results table ----------------
fuel = [R.fuel]'; soc_end = [R.soc_end]';
fc = arrayfun(corr, R)';
L100 = fc / 1000 / P.rho_petrol / km * 100;
sl = table(names', round(fuel, 1), round(soc_end, 3), round(fc, 1), round(L100, 2), ...
    'VariableNames', {'Strategy', 'Fuel_g', 'Final_SOC', 'SOC_corrected_fuel_g', 'L_per_100km'});
writetable(sl, fullfile(here, 'simulink_results.csv'));
disp(sl);

% ---------------- Compare with Python ----------------
py = readtable(fullfile(here, 'python_results.csv'), 'VariableNamingRule', 'preserve');
py_fc = zeros(numel(names), 1);
for i = 1:numel(names)
    py_fc(i) = py{strcmp(py.Strategy, names{i}), 'SOC-corrected fuel [g]'};
end
cmp = table(names', py_fc, round(fc, 1), round((fc - py_fc) ./ py_fc * 100, 2), ...
    'VariableNames', {'Strategy', 'Python_g', 'Simulink_g', 'Difference_pct'});
writetable(cmp, fullfile(here, 'python_vs_simulink.csv'));
disp(cmp);

% ---------------- Plots ----------------
f1 = figure('Color', 'w', 'Position', [100 100 900 420]);
hold on
for i = 1:numel(R)
    plot(0:numel(R(i).soc) - 1, R(i).soc, 'LineWidth', 1.3);
end
hold off; grid on
xlabel('Time [s]'); ylabel('SOC [-]');
title('Simulink: battery state of charge on NEDC');
legend(names, 'Location', 'southwest');
exportgraphics(f1, fullfile(here, 'simulink_soc.png'), 'Resolution', 150);

f2 = figure('Color', 'w', 'Position', [100 100 700 380]);
bar(categorical(names, names), [py_fc, fc]);
ylabel('SOC-corrected fuel [g]'); legend('Python', 'Simulink', 'Location', 'northwest');
title('Same model in two tools: Python vs Simulink'); grid on
exportgraphics(f2, fullfile(here, 'python_vs_simulink.png'), 'Resolution', 150);

% picture of the model itself
print(['-s' mdl], '-dpng', '-r150', fullfile(here, 'ems_hev_model.png'));
fprintf('\nDone. Results and plots saved in %s\n', here);

% =====================================================================
function r = run_one(mdl, t, vmid, acc, id, s, kp, P)
in = Simulink.SimulationInput(mdl);
in = in.setVariable('vmid_data', [t, vmid]);
in = in.setVariable('acc_data', [t, acc]);
in = in.setVariable('strategy_id', id);
in = in.setVariable('ecms_s', s);
in = in.setVariable('ecms_kp', kp);
in = in.setVariable('soc0', P.soc0);
out = sim(in);
r.soc = [out.soc_log(:); out.socnext_log(end)];
r.soc_end = out.socnext_log(end);
r.fuel = sum(out.fuel_log);
r.pgen = out.pgen_log(:);
end
