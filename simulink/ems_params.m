function P = ems_params()
%EMS_PARAMS  Vehicle, battery and generator parameters.
%   Identical to the Python model (ems/model.py) so both tools can be compared.
P.mass        = 1500;    % kg
P.cd          = 0.30;    % drag coefficient
P.area        = 2.2;     % m^2
P.crr         = 0.010;   % rolling resistance
P.rho_air     = 1.2;     % kg/m^3
P.g           = 9.81;
P.eta_drive   = 0.88;    % bus -> wheel
P.eta_regen   = 0.70;    % wheel -> bus
P.p_regen_max = 30e3;    % W

P.cap_ah  = 6.5;         % Ah
P.voc_nom = 230;         % V at SOC 0.6
P.r_int   = 0.30;        % Ohm
P.pb_max  = 30e3;        % W
P.soc_min = 0.40;
P.soc_max = 0.80;

P.pg_max    = 50e3;      % W
P.p_best    = 28e3;      % W
P.eta_best  = 0.34;
P.eta_min   = 0.12;
P.idle_fuel = 0.15;      % g/s

P.LHV        = 42.6e6;   % J/kg petrol
P.rho_petrol = 0.745;    % kg/L
P.soc0       = 0.6;
end
