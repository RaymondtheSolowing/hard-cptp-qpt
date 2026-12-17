%% plot_fig1_part1a.m
% Plot Fig. 1 of the paper (panels a-d) from the Part 1A output
%   part1a_cptp_strategy_vs_N.mat
% written by `hardcptp-fig1` (physicality diagnostics in float64).
%
% The MAT file is looked up in: the current folder, ../results next to this
% script, and ../results/paper (the files used for the published figure).
%
% Outputs (in the current folder):
%   part1a_infidelity_separate.*          -> Fig. 1(a)
%   part1a_frobenius_error_separate.*     -> Fig. 1(b)
%   part1a_cp_violation_separate_float64.*   -> Fig. 1(c)
%   part1a_cptp_violation_separate_float64.* -> Fig. 1(d)
%   part1a_cptp_strategy_vs_N_matlab_panel_float64.* (combined 2x2 panel)

clear; clc; close all;

%% Locate MAT file robustly
mat_name = 'part1a_cptp_strategy_vs_N.mat';
fallback_name = 'part1a_cptp_strategy_vs_N_float64phys.mat';  % name used for the published run

script_dir = fileparts(mfilename('fullpath'));

candidate_files = {
    fullfile(pwd, mat_name)
    fullfile(script_dir, '..', 'results', mat_name)
    fullfile(script_dir, '..', 'results', 'paper', fallback_name)
    fullfile(pwd, fallback_name)
};

mat_file = '';
for i = 1:numel(candidate_files)
    if isfile(candidate_files{i})
        mat_file = candidate_files{i};
        break;
    end
end

if isempty(mat_file)
    [fname, fpath] = uigetfile({'*.mat','MAT-files (*.mat)'}, ...
        'Select Part 1A MAT file', mat_name);
    if isequal(fname,0)
        error(['Part 1A MAT file not found. Put this script in the same folder as ', ...
               mat_name, ' or select the file manually.']);
    end
    mat_file = fullfile(fpath, fname);
end

fprintf('Loading MAT file:\n  %s\n', mat_file);
data = load(mat_file);

%% Basic data
assert(isfield(data, 'N_list'), 'N_list is missing from the MAT file.');
N = double(data.N_list(:).');

curve_keys = {
    'hard_cptp_r4',                  'Hard-CPTP $r=4$',              '-o';
    'hard_cptp_r8',                  'Hard-CPTP $r=8$',              '-s';
    'hard_cptp_r16',                 'Hard-CPTP $r=16$',             '-^';
    'unconstrained_raw',             'Unconstrained raw',            '-d';
    'unconstrained_plus_projection', 'Unconstrained + correction',   '-p';
};

fig_w = 5.4;
fig_h = 4.1;
lw = 2.0;
ms = 7;
fs = 13;

%% 1. Reconstruction infidelity
figure('Units','inches','Position',[1 1 fig_w fig_h]);
hold on; box on; grid on;

for k = 1:size(curve_keys,1)
    yF = get_metric(data, curve_keys{k,1}, 'fidelity');
    y = max(1 - yF, 1e-8);   % avoid zero on log scale
    semilogx(N, y, curve_keys{k,3}, ...
        'LineWidth', lw, 'MarkerSize', ms, 'DisplayName', curve_keys{k,2});
end

format_log2_xaxis(N, fs);
set(gca, 'YScale', 'log');
xlabel('Training process samples $N$', 'Interpreter','latex');
ylabel('Process infidelity $1-F$', 'Interpreter','latex');
title('Reconstruction infidelity', 'Interpreter','latex');
legend('Location','southwest', 'Interpreter','latex', 'FontSize', 9);

save_current_figure('part1a_infidelity_separate');

%% 2. Reconstruction Frobenius error
figure('Units','inches','Position',[1 1 fig_w fig_h]);
hold on; box on; grid on;

for k = 1:size(curve_keys,1)
    y = get_metric(data, curve_keys{k,1}, 'ferr');
    semilogx(N, y, curve_keys{k,3}, ...
        'LineWidth', lw, 'MarkerSize', ms, 'DisplayName', curve_keys{k,2});
end

format_log2_xaxis(N, fs);
set(gca, 'YScale', 'log');
xlabel('Training process samples $N$', 'Interpreter','latex');
ylabel('$\|S_{\rm pred}-S_{\rm gt}\|_F$', 'Interpreter','latex');
title('Reconstruction error', 'Interpreter','latex');
legend('Location','northeast', 'Interpreter','latex', 'FontSize', 9);

save_current_figure('part1a_frobenius_error_separate');

%% 3. CP violation rate
figure('Units','inches','Position',[1 1 fig_w fig_h]);
hold on; box on; grid on;

for k = 1:size(curve_keys,1)
    y = get_metric(data, curve_keys{k,1}, 'cp_viol');
    semilogx(N, y, curve_keys{k,3}, ...
        'LineWidth', lw, 'MarkerSize', ms, 'DisplayName', curve_keys{k,2});
end

format_log2_xaxis(N, fs);
xlabel('Training process samples $N$', 'Interpreter','latex');
ylabel('Fraction with negative Choi eigenvalue', 'Interpreter','latex');
title('CP violation rate', 'Interpreter','latex');
legend('Location','east', 'Interpreter','latex', 'FontSize', 9);
ylim([-0.05 1.05]);

save_current_figure('part1a_cp_violation_separate_float64');

%% 4. CPTP violation rate
figure('Units','inches','Position',[1 1 fig_w fig_h]);
hold on; box on; grid on;

for k = 1:size(curve_keys,1)
    y = get_metric(data, curve_keys{k,1}, 'cptp_viol');
    semilogx(N, y, curve_keys{k,3}, ...
        'LineWidth', lw, 'MarkerSize', ms, 'DisplayName', curve_keys{k,2});
end

format_log2_xaxis(N, fs);
xlabel('Training process samples $N$', 'Interpreter','latex');
ylabel('Fraction violating CP or TP', 'Interpreter','latex');
title('CPTP violation rate, $\epsilon_{\rm TP}=10^{-2}$', 'Interpreter','latex');
legend('Location','east', 'Interpreter','latex', 'FontSize', 9);
ylim([-0.05 1.05]);

save_current_figure('part1a_cptp_violation_separate_float64');

%% 5. Combined 2x2 panel matching the Python figure
figure('Units','inches','Position',[1 1 11.0 8.2]);

% Panel (a): infidelity
subplot(2,2,1); hold on; box on; grid on;
for k = 1:size(curve_keys,1)
    yF = get_metric(data, curve_keys{k,1}, 'fidelity');
    y = max(1 - yF, 1e-8);
    semilogx(N, y, curve_keys{k,3}, 'LineWidth', lw, 'MarkerSize', ms, ...
        'DisplayName', curve_keys{k,2});
end
format_log2_xaxis(N, fs);
set(gca, 'YScale', 'log');
xlabel('Training process samples $N$', 'Interpreter','latex');
ylabel('Process infidelity $1-F$', 'Interpreter','latex');
title('(a) Reconstruction infidelity', 'Interpreter','latex');

% Panel (b): Frobenius error
subplot(2,2,2); hold on; box on; grid on;
for k = 1:size(curve_keys,1)
    y = get_metric(data, curve_keys{k,1}, 'ferr');
    semilogx(N, y, curve_keys{k,3}, 'LineWidth', lw, 'MarkerSize', ms, ...
        'DisplayName', curve_keys{k,2});
end
format_log2_xaxis(N, fs);
set(gca, 'YScale', 'log');
xlabel('Training process samples $N$', 'Interpreter','latex');
ylabel('$\|S_{\rm pred}-S_{\rm gt}\|_F$', 'Interpreter','latex');
title('(b) Reconstruction error', 'Interpreter','latex');
legend('Location','northeast', 'Interpreter','latex', 'FontSize', 8);

% Panel (c): CP violation
subplot(2,2,3); hold on; box on; grid on;
for k = 1:size(curve_keys,1)
    y = get_metric(data, curve_keys{k,1}, 'cp_viol');
    semilogx(N, y, curve_keys{k,3}, 'LineWidth', lw, 'MarkerSize', ms, ...
        'DisplayName', curve_keys{k,2});
end
format_log2_xaxis(N, fs);
xlabel('Training process samples $N$', 'Interpreter','latex');
ylabel('Fraction with negative Choi eigenvalue', 'Interpreter','latex');
title('(c) CP violation rate', 'Interpreter','latex');
ylim([-0.05 1.05]);

% Panel (d): CPTP violation
subplot(2,2,4); hold on; box on; grid on;
for k = 1:size(curve_keys,1)
    y = get_metric(data, curve_keys{k,1}, 'cptp_viol');
    semilogx(N, y, curve_keys{k,3}, 'LineWidth', lw, 'MarkerSize', ms, ...
        'DisplayName', curve_keys{k,2});
end
format_log2_xaxis(N, fs);
xlabel('Training process samples $N$', 'Interpreter','latex');
ylabel('Fraction violating CP or TP', 'Interpreter','latex');
title('(d) CPTP violation rate, $\epsilon_{\rm TP}=10^{-2}$', 'Interpreter','latex');
ylim([-0.05 1.05]);

sgtitle('Part 1A: CPTP implementation strategies for process reconstruction', ...
    'Interpreter','latex', 'FontSize', 15);

save_current_figure('part1a_cptp_strategy_vs_N_matlab_panel_float64');

disp('Saved separate figures and combined 2x2 panel.');

%% Helper functions
function y = get_metric(data, key, metric)
    % Primary current Python field name.
    candidates = {
        [key '_' metric]
        % Legacy alternatives:
        strrep([key '_' metric], 'projection', 'correction')
        strrep([key '_' metric], 'correction', 'projection')
    };

    for i = 1:numel(candidates)
        varname = candidates{i};
        if isfield(data, varname)
            y = double(data.(varname));
            y = y(:).';
            return;
        end
    end

    fields = fieldnames(data);
    msg = sprintf('Variable for key="%s", metric="%s" not found.\nAvailable similar fields:\n', key, metric);
    for i = 1:numel(fields)
        if contains(fields{i}, metric) || contains(fields{i}, key)
            msg = sprintf('%s  %s\n', msg, fields{i});
        end
    end
    error(msg);
end

function format_log2_xaxis(N, fs)
    set(gca, ...
        'XScale', 'log', ...
        'XTick', N, ...
        'XTickLabel', string(N), ...
        'FontSize', fs);
    xlim([min(N)*0.9, max(N)*1.1]);
end

function save_current_figure(base_name)
    saveas(gcf, [base_name '.fig']);
    saveas(gcf, [base_name '.png']);
    try
        exportgraphics(gcf, [base_name '.pdf'], 'ContentType','vector');
    catch
        print(gcf, [base_name '.pdf'], '-dpdf', '-painters');
    end
end
