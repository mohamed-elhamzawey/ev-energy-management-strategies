function pg = ems_fuzzy(p_dem, soc)
%EMS_FUZZY  Mamdani fuzzy controller (9 rules, centroid defuzzification).
%   Inputs SOC and power demand (Low/Medium/High), output generator power.
%   Same membership functions and rules as ems/strategies.py (FuzzyEMS).
soc_sets = [0.40 0.40 0.55; 0.45 0.60 0.75; 0.65 0.80 0.80];          % Low Medium High
p_sets   = [-30e3 -30e3 8e3; 0 12e3 25e3; 15e3 40e3 40e3];             % Low Medium High
out_sets = [0 0 8e3; 2e3 14e3 24e3; 18e3 28e3 38e3; 30e3 50e3 50e3];  % Zero Low Optimal High
rules = [3 3 4;      % rows: SOC Low/Medium/High, cols: Pdem Low/Medium/High
         1 2 3;      % values: 1 Zero, 2 Low, 3 Optimal, 4 High
         1 1 1];
off_threshold = 15e3;

x = linspace(0, 50e3, 201);
pc = min(max(p_dem, -30e3), 40e3);
mu_s = zeros(1, 3); mu_p = zeros(1, 3);
for i = 1:3
    mu_s(i) = tri(soc, soc_sets(i, :));
    mu_p(i) = tri(pc, p_sets(i, :));
end
agg = zeros(1, 201);
for i = 1:3
    for j = 1:3
        w = min(mu_s(i), mu_p(j));
        if w > 0
            mf = zeros(1, 201);
            for k = 1:201
                mf(k) = tri(x(k), out_sets(rules(i, j), :));
            end
            agg = max(agg, min(w, mf));
        end
    end
end
if sum(agg) == 0
    pg = 0;
else
    pg = sum(agg .* x) / sum(agg);
    if pg < off_threshold
        pg = 0;
    end
end
end

function m = tri(x, abc)
a = abc(1); b = abc(2); c = abc(3);
if b == a, left = 1; else, left = min(max((x - a) / (b - a), 0), 1); end
if c == b, right = 1; else, right = min(max((c - x) / (c - b), 0), 1); end
m = min(left, right);
end
