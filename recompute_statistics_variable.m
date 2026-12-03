%=======================================================================%
% recompute_statistics_variable.m —— 不重跑实验，直接重新计算统计检验    %
%                                        （Variable VM 场景）            %
%-----------------------------------------------------------------------%
% 用法：先运行过 main_experiment_variable_VM.m（生成 results_all_F24_   %
%       variable.mat），之后任何时候执行本脚本即可重新生成：             %
%       Friedman / Nemenyi / Wilcoxon / Kendall's W / 95%CI / PIR        %
%       的 console 输出、CSV、LaTeX 表、CD 图与平均排名图。              %
%=======================================================================%
clc; clear;

mat_file = './variable_results/results_all_F24_variable.mat';  % 已保存的总结果
if ~exist(mat_file, 'file')
    error('未找到 %s，请先运行 main_experiment_variable_VM.m', mat_file);
end

S = load(mat_file);   % 含 results_all / stats_all / params / algo_config
results_all = S.results_all;
params      = S.params;
algo_config = S.algo_config;
func_name   = [params.Func, num2str(params.Func_num)];

% 如需覆盖设置（可选）：
% params.output_path = './variable_results/';   % 统计结果输出到其 stats/ 子目录
% params.alpha = 0.05;

fprintf('Recomputing statistical tests from %s ...\n', mat_file);
run_statistical_tests(results_all, params, algo_config, func_name);
fprintf('Done. Outputs in %s\n', fullfile(params.output_path, 'stats'));
