%=======================================================================%
% run_ablation_sensitivity_stats.m                                      %
%-----------------------------------------------------------------------%
% 目的：为 Reviewer 2 (comment 2) / Reviewer 3 的要求，重跑消融与单因子 %
%       敏感性实验，并保存【逐 run】原始结果，以便做配对统计检验。      %
%                                                                       %
% 设计要点（与主实验严格对齐）：                                        %
%   * 数据集：GoCJ_Dataset_500.txt                                   %
%   * VM 配置：fixed_results/datasets_used/vm_powers_N500_M50.txt        %
%     （即主实验 N=500 实际使用的那一份 VM 容量向量）                   %
%   * 运行种子：rng(get_run_seed(20260000, 5, run))，run = 1..20         %
%     => baseline 配置与主实验 N=500 的 BRKGA 结果【逐位一致】           %
%     => 各配置共用同一批种子，构成配对样本（共同随机数），             %
%        因而可用 Wilcoxon 符号秩检验做配对比较                        %
%   * 每个配置 20 次独立运行，记录 makespan / DI / RU / 运行时间        %
%                                                                       %
% 输出：./ablation_sensitivity/runs_all.csv   （逐 run 明细）           %
%       ./ablation_sensitivity/summary.csv    （均值/标准差）           %
%       ./ablation_sensitivity/raw.mat                                 %
%=======================================================================%
clc; clear; close all;
addpath(pwd);

out_dir = './ablation_sensitivity';
if ~exist(out_dir, 'dir'), mkdir(out_dir); end
diary(fullfile(out_dir, 'run_log.txt'));

seed_base = 20260000;
size_idx  = 5;              % N = 500
num_runs  = 20;
Max_iter  = 1000;
PopSize   = 100;

tasks = readmatrix('GoCJ_Dataset_500.txt')';
vm_powers = readmatrix('./fixed_results/datasets_used/vm_powers_N500_M50.txt');
if size(vm_powers,1) > 1, vm_powers = vm_powers'; end
vm_powers = vm_powers(:)';
N_vm = numel(vm_powers);
dim  = numel(tasks);
fprintf('N tasks = %d, M VMs = %d, max vm = %.1f, min vm = %.1f\n', ...
    dim, N_vm, max(vm_powers), min(vm_powers));

% ---------------- 配置清单（唯一化，baseline 只跑一次） ----------------
C = struct('id', {}, 'family', {}, 'param', {}, 'value', {}, ...
           'pe', {}, 'pm', {}, 'rho', {});
C(end+1) = mk('BASE',    'baseline', '-',    NaN,  0.10, 0.15, 0.70);
C(end+1) = mk('NOELITE', 'ablation', 'pe',   0.00, 0.00, 0.15, 0.70);
C(end+1) = mk('NOMUT',   'ablation', 'pm',   0.00, 0.10, 0.00, 0.70);
C(end+1) = mk('PE005',   'pe',       'pe',   0.05, 0.05, 0.15, 0.70);
C(end+1) = mk('PE015',   'pe',       'pe',   0.15, 0.15, 0.15, 0.70);
C(end+1) = mk('PE020',   'pe',       'pe',   0.20, 0.20, 0.15, 0.70);
C(end+1) = mk('PE025',   'pe',       'pe',   0.25, 0.25, 0.15, 0.70);
C(end+1) = mk('PM005',   'pm',       'pm',   0.05, 0.10, 0.05, 0.70);
C(end+1) = mk('PM010',   'pm',       'pm',   0.10, 0.10, 0.10, 0.70);
C(end+1) = mk('PM020',   'pm',       'pm',   0.20, 0.10, 0.20, 0.70);
C(end+1) = mk('PM025',   'pm',       'pm',   0.25, 0.10, 0.25, 0.70);
C(end+1) = mk('PM030',   'pm',       'pm',   0.30, 0.10, 0.30, 0.70);
C(end+1) = mk('RHO050',  'rho',      'rho',  0.50, 0.10, 0.15, 0.50);  % = Unbiased-X
C(end+1) = mk('RHO060',  'rho',      'rho',  0.60, 0.10, 0.15, 0.60);
C(end+1) = mk('RHO080',  'rho',      'rho',  0.80, 0.10, 0.15, 0.80);
C(end+1) = mk('RHO090',  'rho',      'rho',  0.90, 0.10, 0.15, 0.90);

nC = numel(C);
S = zeros(nC, num_runs);  D = zeros(nC, num_runs);
R = zeros(nC, num_runs);  T = zeros(nC, num_runs);
converged_curves = zeros(nC, num_runs, Max_iter);

fprintf('Total configurations: %d, runs each: %d\n', nC, num_runs);
t_all = tic;
for c = 1:nC
    cfg.elite_ratio  = C(c).pe;
    cfg.mutant_ratio = C(c).pm;
    cfg.bias         = C(c).rho;
    fprintf('[%d/%d] %-8s pe=%.2f pm=%.2f rho=%.2f ...\n', c, nC, ...
        C(c).id, C(c).pe, C(c).pm, C(c).rho);
    for run = 1:num_runs
        rng(get_run_seed(seed_base, size_idx, run), 'twister');
        t0 = tic;
        [best, bestpos, curve] = BRKGA_cfg(PopSize, Max_iter, 0, 1, dim, ...
            @F24_obj, tasks, vm_powers, cfg);
        T(c, run) = toc(t0);
        S(c, run) = best;
        [di, ru] = compute_di_ru(bestpos, tasks, vm_powers);
        D(c, run) = di;  R(c, run) = ru;
        converged_curves(c, run, :) = curve;
    end
    fprintf('    mean = %.2f s, sd = %.2f s, DI = %.4f, RU = %.2f%%\n', ...
        mean(S(c,:)), std(S(c,:), 0), mean(D(c,:)), mean(R(c,:)));
end
fprintf('Elapsed: %.1f min\n', toc(t_all)/60);

% ---------------- 逐 run CSV ----------------
fid = fopen(fullfile(out_dir, 'runs_all.csv'), 'w');
fprintf(fid, 'config,family,param,value,run,makespan,DI,RU,runtime\n');
for c = 1:nC
    for run = 1:num_runs
        fprintf(fid, '%s,%s,%s,%.2f,%d,%.6f,%.6f,%.6f,%.3f\n', C(c).id, ...
            C(c).family, C(c).param, C(c).value, run, S(c,run), D(c,run), ...
            R(c,run), T(c,run));
    end
end
fclose(fid);

% ---------------- 汇总 CSV ----------------
fid = fopen(fullfile(out_dir, 'summary.csv'), 'w');
fprintf(fid, 'config,family,param,value,mean,sd,median,min,max,DI,RU,runtime\n');
for c = 1:nC
    fprintf(fid, '%s,%s,%s,%.2f,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%.3f,%.2f\n', ...
        C(c).id, C(c).family, C(c).param, C(c).value, mean(S(c,:)), ...
        std(S(c,:), 0), median(S(c,:)), min(S(c,:)), max(S(c,:)), ...
        mean(D(c,:)), mean(R(c,:)), mean(T(c,:)));
end
fclose(fid);

save(fullfile(out_dir, 'raw.mat'), 'C', 'S', 'D', 'R', 'T', ...
    'converged_curves', 'seed_base', 'size_idx', 'num_runs', '-v7.3');

diary off;

% ---------------- 局部函数 ----------------
function s = mk(id, family, param, value, pe, pm, rho)
    s = struct('id', id, 'family', family, 'param', param, 'value', value, ...
               'pe', pe, 'pm', pm, 'rho', rho);
end

function [DI, RU] = compute_di_ru(x, tasks, vm_powers)
    N = length(vm_powers);
    x_clamped = max(min(x, 1), 0);
    vm_idx = floor(x_clamped * N) + 1;
    vm_idx = max(min(vm_idx, N), 1);
    T_time = zeros(1, N);
    for i = 1:N
        task_ids = (vm_idx == i);
        T_time(i) = sum(tasks(task_ids)) / vm_powers(i);
    end
    DI = (max(T_time) - min(T_time)) / mean(T_time);
    RU = sum(T_time) / (max(T_time) * N) * 100;
end
