%% plot_figs2to4_part1b.m
% Plot Figs. 2-4 of the paper from the Part 1B output
%   part1b_dissipative_entanglement_dynamics.mat
% written by `hardcptp-entanglement`.
%
% The MAT file is looked up in: the current folder, ../results next to this
% script, and ../results/paper (the file used for the published figures).
%
% Outputs (in the current folder):
%   surface_ground_truth.*, surface_<model>.*  -> Fig. 2(a)-(f)
%   error_<model>.*                             -> Fig. 3(a)-(e)
%   entanglement_cross_section.*                -> Fig. 4
%   metrics.*                                   -> bar chart of the Table I metrics

clear; clc; close all;

matname = 'part1b_dissipative_entanglement_dynamics.mat';
script_dir = fileparts(mfilename('fullpath'));
candidates = {fullfile(pwd, matname), ...
              fullfile(script_dir, '..', 'results', matname), ...
              fullfile(script_dir, '..', 'results', 'paper', matname)};
matfile = '';
for i = 1:numel(candidates)
    if isfile(candidates{i}); matfile = candidates{i}; break; end
end
if isempty(matfile)
    [fname, fpath] = uigetfile('*.mat', 'Select part1b_dissipative_entanglement_dynamics.mat');
    if isequal(fname,0)
        error('No .mat file selected.');
    end
    matfile = fullfile(fpath, fname);
end

data = load(matfile);

t = data.t_grid(:).';
gamma = data.gamma_grid(:).';
[T, G] = meshgrid(t, gamma);
Cgt = data.C_ground_truth;

curves = {
    'hard_cptp_r4',                  'Hard-CPTP $r=4$',              'hard_cptp_r4';
    'hard_cptp_r8',                  'Hard-CPTP $r=8$',              'hard_cptp_r8';
    'hard_cptp_r16',                 'Hard-CPTP $r=16$',             'hard_cptp_r16';
    'unconstrained_raw',             'Unconstrained raw',            'unconstrained_raw';
    'unconstrained_plus_projection', 'Unconstrained + correction',   'unconstrained_plus_correction';
};

% Match the color scheme used in the Part 1A line plots:
% blue, orange, yellow, purple, green.
colors = [
    0.0000 0.4470 0.7410;  % Hard-CPTP r=4
    0.8500 0.3250 0.0980;  % Hard-CPTP r=8
    0.9290 0.6940 0.1250;  % Hard-CPTP r=16
    0.4940 0.1840 0.5560;  % Unconstrained raw
    0.4660 0.6740 0.1880;  % Unconstrained + correction
];

AZ = -37.5;
EL = 30;

% Match Part 1A publication font/line settings
fs = 13;
title_fs = 13;
label_fs = 13;
legend_fs = 9;
lw = 2.0;
bar_width = 0.45;
C_zmin = min(0, min(Cgt(:)));
C_zmax = 1.10 * max(Cgt(:));
if C_zmax <= C_zmin
    C_zmax = C_zmin + 1;
end

% Use one common color scale for all concurrence surfaces.
% This preserves the same surface color scheme across the separated figures.
C_cmin = min(Cgt(:));
C_cmax = max(Cgt(:));
for kk = 1:size(curves,1)
    Ctmp = data.(['C_' curves{kk,1}]);
    C_cmin = min(C_cmin, min(Ctmp(:)));
    C_cmax = max(C_cmax, max(Ctmp(:)));
end
if C_cmax <= C_cmin
    C_cmax = C_cmin + 1;
end

%% 1. Entanglement dynamics: six separated 3D surface figures
% Ground truth surface
figure('Units','inches','Position',[1 1 5.8 4.6]);
surf(T, G, Cgt, 'EdgeColor','none');

title('Ground truth', 'Interpreter','latex', 'FontSize', title_fs);
xlabel('$t$', 'Interpreter','latex', 'FontSize', label_fs);
ylabel('$\gamma$', 'Interpreter','latex', 'FontSize', label_fs);
zlabel('$\mathcal{C}$', 'Interpreter','latex', 'FontSize', label_fs);
view(AZ, EL); grid on; axis tight; zlim([C_zmin C_zmax]);
set(gca, 'FontSize', fs);
set(gcf, 'Color', 'w');
exportgraphics(gcf, 'surface_ground_truth.pdf', 'ContentType','vector');
exportgraphics(gcf, 'surface_ground_truth.png', 'Resolution',300);
savefig(gcf, 'surface_ground_truth.fig');

% Five reconstructed-process surfaces
for k = 1:size(curves,1)
    key = curves{k,1};
    label = curves{k,2};
    fname = curves{k,3};
    C = data.(['C_' key]);

    figure('Units','inches','Position',[1 1 5.8 4.6]);
    surf(T, G, C, 'EdgeColor','none');
    
    title(label, 'Interpreter','latex', 'FontSize', title_fs);
    xlabel('$t$', 'Interpreter','latex', 'FontSize', label_fs);
    ylabel('$\gamma$', 'Interpreter','latex', 'FontSize', label_fs);
    zlabel('$\mathcal{C}$', 'Interpreter','latex', 'FontSize', label_fs);
    view(AZ, EL); grid on; axis tight; zlim([C_zmin C_zmax]);
    set(gca, 'FontSize', fs);
    set(gcf, 'Color', 'w');
    exportgraphics(gcf, ['surface_' fname '.pdf'], 'ContentType','vector');
    exportgraphics(gcf, ['surface_' fname '.png'], 'Resolution',300);
    savefig(gcf, ['surface_' fname '.fig']);
end

%% 2. Absolute concurrence reconstruction error: five separated heatmap figures
max_err = 0;
for k = 1:size(curves,1)
    E = data.(['AbsErr_' curves{k,1}]);
    max_err = max(max_err, max(E(:)));
end
if max_err <= 0
    max_err = 1;
end

for k = 1:size(curves,1)
    key = curves{k,1};
    label = curves{k,2};
    fname = curves{k,3};
    E = data.(['AbsErr_' key]);

    figure('Units','inches','Position',[1 1 5.2 4.3]);
    imagesc(t, gamma, E);
    set(gca,'YDir','normal');
    caxis([0 max_err]);
    colormap(turbo);
    colorbar;
    title(label, 'Interpreter','latex', 'FontSize', title_fs);
    xlabel('$t$', 'Interpreter','latex', 'FontSize', label_fs);
    ylabel('$\gamma$', 'Interpreter','latex', 'FontSize', label_fs);
    set(gca, 'FontSize', fs);
    set(gcf, 'Color', 'w');
    exportgraphics(gcf, ['error_' fname '.pdf'], 'ContentType','vector');
    exportgraphics(gcf, ['error_' fname '.png'], 'Resolution',300);
    savefig(gcf, ['error_' fname '.fig']);
end

%% 3. Cross-section at fixed gamma
GammaCross = 0.45;
[~, ig] = min(abs(gamma - GammaCross));
GammaUsed = gamma(ig);

figure('Units','inches','Position',[1 1 6.5 4.2]);
hold on; box on; grid on;
plot(t, Cgt(ig,:), 'k-', 'LineWidth', 2.2, 'DisplayName','Ground truth');
line_colors = [
    0.8500 0.3250 0.0980;  % r=4
    0.9290 0.6940 0.1250;  % r=8
    0.4940 0.1840 0.5560;  % r=16
    0.4660 0.6740 0.1880;  % unconstrained raw
    0.3010 0.7450 0.9330;  % unconstrained + correction
];
for k = 1:size(curves,1)
    key = curves{k,1};
    label = curves{k,2};
    C = data.(['C_' key]);
    plot(t, C(ig,:), 'LineWidth', lw, 'Color', line_colors(k,:), 'DisplayName', label);
end
xlabel('$t$', 'Interpreter','latex', 'FontSize', label_fs);
ylabel('Concurrence $\mathcal{C}$', 'Interpreter','latex', 'FontSize', label_fs);
title(sprintf('Concurrence cross-section at $\\gamma=%.3g$', GammaUsed), 'Interpreter','latex', 'FontSize', title_fs);
legend('Interpreter','latex', 'Location','best', 'FontSize', legend_fs);
set(gca, 'FontSize', fs);
set(gcf, 'Color', 'w');
exportgraphics(gcf, 'entanglement_cross_section.pdf', 'ContentType','vector');
exportgraphics(gcf, 'entanglement_cross_section.png', 'Resolution',300);
savefig(gcf, 'entanglement_cross_section.fig');

%% 4. Metrics
R2 = zeros(size(curves,1),1);
RMSE = zeros(size(curves,1),1);
MAPE = zeros(size(curves,1),1);

for k = 1:size(curves,1)
    key = curves{k,1};
    R2(k) = data.([key '_R2']);
    RMSE(k) = data.([key '_RMSE']);
    MAPE(k) = data.([key '_MAPE_percent']);
end

method_labels = { ...
    'Hard-CPTP r=4', ...
    'Hard-CPTP r=8', ...
    'Hard-CPTP r=16', ...
    'Unconstrained raw', ...
    'Unconstrained + correction'};

x = 1:numel(method_labels);
figure('Units','inches','Position',[1 1 8.2 6.8]);

subplot(3,1,1);
b = bar(x, R2, bar_width, 'FaceColor','flat');
b.CData = colors;
grid on;
ylabel('$R^2$', 'Interpreter','latex', 'FontSize', label_fs);
set(gca, 'XTick', x, 'XTickLabel', [], 'FontSize', fs);
ylim([max(0, min(R2)-0.01), 1.0]);

subplot(3,1,2);
b = bar(x, RMSE, bar_width, 'FaceColor','flat');
b.CData = colors;
grid on;
ylabel('RMSE', 'Interpreter','latex', 'FontSize', label_fs);
set(gca, 'XTick', x, 'XTickLabel', [], 'FontSize', fs);
ytickformat('%.3g');

subplot(3,1,3);
b = bar(x, MAPE, bar_width, 'FaceColor','flat');
b.CData = colors;
grid on;
ylabel('MAPE (\%)', 'Interpreter','latex', 'FontSize', label_fs);
set(gca, 'XTick', x, 'XTickLabel', method_labels, ...
    'TickLabelInterpreter','none', 'FontSize', fs);
xtickangle(18);

sgtitle('Concurrence reconstruction metrics', 'Interpreter','latex', 'FontSize', title_fs);
set(gcf, 'Color', 'w');
exportgraphics(gcf, 'metrics.pdf', 'ContentType','vector');
exportgraphics(gcf, 'metrics.png', 'Resolution',300);
savefig(gcf, 'entanglement_metrics.fig');

disp('Done plotting Part 1B entanglement dynamics from MAT file.');
