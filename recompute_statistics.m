%=======================================================================%
% recompute_statistics.m —— 不重跑实验，直接从已存结果重新计算统计检验   %
%-----------------------------------------------------------------------%
% 用法：先运行过 main_experiment_fixed_VM.m（生成 results_all_F24_fixed.%
%       mat），之后任何时候执行本脚本即可重新生成：                      %
%       Friedman / Nemenyi / Wilcoxon / Kendall's W / 95%CI / PIR        %
%       的 console 输出、CSV、LaTeX 表、CD 图与平均排名图。              %
% 说明：可在此修改输出路径或 alpha 后重跑，无需重复耗时实验。            %
%=======================================================================%
clc; clear;

mat_file = './fixed_results/results_all_F24_fixed.mat';  % 已保存的总结果
if ~exist(mat_file, 'file')
    error('未找到 %s，请先运行 main_experiment_fixed_VM.m', mat_file);
end

S = load(mat_file);   % 含 results_all / stats_all / params / algo_config
results_all = S.results_all;
params      = S.params;
algo_config = S.algo_config;
func_name   = [params.Func, num2str(params.Func_num)];

% 如需覆盖设置（可选）：
% params.output_path = './fixed_results/';   % 统计结果输出到其 stats/ 子目录
% params.alpha = 0.05;

fprintf('Recomputing statistical tests from %s ...\n', mat_file);
run_statistical_tests(results_all, params, algo_config, func_name);
fprintf('Done. Outputs in %s\n', fullfile(params.output_path, 'stats'));
