function v = ems_nedc()
%EMS_NEDC  NEDC speed profile in m/s at 1 s steps (1181 samples, 0..1180 s),
%   rebuilt from the official segment table (4 x ECE-15 + EUDC).
ece = [11 0; 4 15; 8 15; 2 10; 3 0; 21 0; 5 15; 2 15; 5 32; 24 32; 8 10; 3 0; 21 0; ...
       5 15; 2 15; 9 35; 2 35; 8 50; 12 50; 8 35; 13 35; 2 35; 7 10; 3 0; 7 0];
eudc = [20 0; 5 15; 2 15; 9 35; 2 35; 8 50; 2 50; 13 70; 50 70; 8 50; 69 50; 13 70; ...
        50 70; 35 100; 30 100; 20 120; 10 120; 16 80; 8 50; 10 0; 20 0];
v = build(ece);
for k = 1:3
    e = build(ece);
    v = [v; e(2:end)]; %#ok<AGROW>
end
e = build(eudc);
v = [v; e(2:end)] / 3.6;
end

function v = build(seg)
v = 0; cur = 0;
for i = 1:size(seg, 1)
    d = seg(i, 1); vend = seg(i, 2);
    x = linspace(cur, vend, d + 1)';
    v = [v; x(2:end)]; %#ok<AGROW>
    cur = vend;
end
end
