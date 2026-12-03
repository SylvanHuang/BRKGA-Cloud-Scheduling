%=======================================================================%
% test_reproduce.m —— 校验 BRKGA_cfg 在 baseline 参数下与主实验逐位一致  %
%=======================================================================%
clc; clear;
addpath(pwd);
tasks = readmatrix('GoCJ_Dataset_500.txt')';
vm_powers = readmatrix('./fixed_results/datasets_used/vm_powers_N500_M50.txt');
if size(vm_powers,1) > 1, vm_powers = vm_powers'; end
vm_powers = vm_powers(:)';

cfg.elite_ratio = 0.10; cfg.mutant_ratio = 0.15; cfg.bias = 0.70;
for run = 1:3
    rng(get_run_seed(20260000, 5, run), 'twister');
    t = tic;
    s = BRKGA_cfg(100, 1000, 0, 1, 500, @F24_obj, tasks, vm_powers, cfg);
    fprintf('run %d: score = %.6f  time = %.2f s\n', run, s, toc(t));
end
