%=======================================================================%
% main_experiment_variable_VM.m                                         %
% 主实验（Variable VM, M = floor(0.1*N)）— 可重复运行 + 完整统计检验版   %
%-----------------------------------------------------------------------%
% 【随机种子约定 —— 与 Fixed VM 版完全一致，跨场景数值才能对应】         %
%   (1) 每次算法调用前执行:                                              %
%           rng(get_run_seed(params.seed_base, size_idx, run), 'twister')%
%       种子只依赖 (规模序号, run序号)，与算法、场景无关                  %
%       => 同一 (规模,run) 下 6 个算法使用完全相同的初始种群             %
%       => N=500 时 M=floor(0.1*500)=50 与 Fixed 场景重合：同一 seed_base%
%          + 同一数据集 + 同一 BRKGA 代码下，两场景 N=500 结果逐位一致   %
%   (2) 数据集：优先读 GoCJ_Dataset_N.txt / vm_powers_M.txt；文件缺失时  %
%       用确定性种子生成并另存到 output/datasets_used/，保证跨脚本一致    %
% 【注意】randn 的具体序列可能随 MATLAB 版本变化，请全程使用同一版本      %
%=======================================================================%
clc; clear all; close all;
warning('off', 'MATLAB:readmatrix:FileNotFound');

%% ===================== 1. 核心参数配置 =====================
params.N = 100;                  % 种群规模
params.Max_iter = 1000;          % 最大迭代次数
params.Func = 'F';               % 函数前缀
params.Func_num = 24;            % 函数编号
params.num_runs = 20;            % 每个算法每个数据集跑20次
params.output_path = './variable_results/';  % 结果保存路径
params.IEEE_font = 'Times New Roman';
params.task_sizes = 100:100:1000;     % 测试的数据集规模（100~1000）
params.vm_ratio = 0.1;           % VM数量 = floor(vm_ratio * N)

% ---------- 可重复性设置（与 Fixed 版相同的 seed_base！）----------
params.seed_base = 20260000;     % 基础种子：与 Fixed/消融/敏感性保持一致
params.use_cache = true;         % true=若 raw_runs 中已有对应文件则跳过重跑
params.alpha = 0.05;             % 显著性水平
params.scenario = 'variable';    % 场景标识：决定 LaTeX 表 label/caption

% 创建结果目录
if ~exist(params.output_path, 'dir'), mkdir(params.output_path); end
if ~exist(fullfile(params.output_path,'raw_runs'), 'dir')
    mkdir(fullfile(params.output_path,'raw_runs'));
end
if ~exist(fullfile(params.output_path,'datasets_used'), 'dir')
    mkdir(fullfile(params.output_path,'datasets_used'));
end
if ~exist(fullfile(params.output_path,'stats'), 'dir')
    mkdir(fullfile(params.output_path,'stats'));
end

% 全局只播种一次（脚本内其他零星随机性）
rng(params.seed_base, 'twister');

% 运行日志
diary(fullfile(params.output_path, 'run_log.txt'));
fprintf('Experiment started: %s\n', datestr(now, 'yyyy-mm-dd HH:MM:SS'));
fprintf('MATLAB version: %s\n', version);
fprintf('seed_base = %d, num_runs = %d, alpha = %.2f, scenario = %s\n', ...
    params.seed_base, params.num_runs, params.alpha, params.scenario);

%% ===================== 2. 算法配置 =====================
algo_config = struct();
algo_config.names = {'BRKGA', 'EMPA', 'GBO', 'PSO_PGA', 'GA_GWO', 'LH_PSO'};
algo_config.count = length(algo_config.names);
algo_config.funcs = {@BRKGA, @EMPA, @GBO, @PSO_PGA, @GA_GWO, @LH_PSO};
algo_config.colors = {[0 0 0], [1 0 0], [0 0 1], [0 0.6 0], [1 0 1], [0 0.6 0.6]};
algo_config.markers = {'o','s','^','d','v','<'};

%% ===================== 3. 初始化多size结果存储 =====================
num_sizes = length(params.task_sizes);
results_all = struct();
results_all.score = zeros(algo_config.count, params.num_runs, num_sizes);
results_all.DI   = zeros(algo_config.count, params.num_runs, num_sizes);
results_all.RU   = zeros(algo_config.count, params.num_runs, num_sizes);
results_all.curve = zeros(algo_config.count, params.num_runs, params.Max_iter, num_sizes);
results_all.run_time = zeros(algo_config.count, num_sizes);
results_all.seeds = zeros(params.num_runs, num_sizes);   % 每个(规模,run)的种子记录
results_all.vm_counts = zeros(1, num_sizes);             % 每个规模的 VM 数

stats_all = zeros(algo_config.count, 5, num_sizes);

%% ===================== 4. 遍历所有数据集规模跑实验 =====================
Function_name = [params.Func, num2str(params.Func_num)];
fprintf('\n=============================================\n');
fprintf('Start Experiments for Function: %s (Cloud Scheduling, Variable VM)\n', Function_name);
fprintf('=============================================\n');

for size_idx = 1:num_sizes
    curr_task_size = params.task_sizes(size_idx);
    curr_vm_count  = max(1, floor(params.vm_ratio * curr_task_size));  % M = floor(0.1N)，与论文一致
    fprintf('\n---------------------------------------------\n');
    fprintf('Running Experiment for Task Size: %d | VM: %d\n', curr_task_size, curr_vm_count);
    fprintf('---------------------------------------------\n');

    % 目标函数（优先 Get_Functions_details，失败则用本文件内置 F24 备份）
    try
        [~, ~, ~, fobj] = Get_Functions_details(Function_name);
    catch
        fobj = @F24_local;
    end
    lb = 0; ub = 1; dim = curr_task_size;

    results = init_results(algo_config.count, params.num_runs, params.Max_iter);

    % 数据集：文件缺失时用确定性种子生成，并落盘保存（供消融/敏感性复用）
    [tasks, vm_powers] = load_dataset(dim, curr_vm_count, params);

    % 记录本规模每个 run 的种子与 VM 数（无论是否走缓存）
    results_all.seeds(:, size_idx) = get_run_seed(params.seed_base, size_idx, 1:params.num_runs)';
    results_all.vm_counts(size_idx) = curr_vm_count;

    for algo_idx = 1:algo_config.count
        algo_name = algo_config.names{algo_idx};
        algo_fun = algo_config.funcs{algo_idx};

        % ---------- 断点续跑：已有该(规模,VM,算法)的原始结果则直接载入 ----------
        raw_file = fullfile(params.output_path, 'raw_runs', ...
            sprintf('raw_%s_N%d_M%d_%s.mat', Function_name, curr_task_size, curr_vm_count, algo_name));
        if params.use_cache && exist(raw_file, 'file')
            S = load(raw_file);
            if isfield(S,'scores') && numel(S.scores) == params.num_runs ...
                    && size(S.curves,2) == params.Max_iter && size(S.best_positions,2) == dim ...
                    && isfield(S,'seed_base') && S.seed_base == params.seed_base
                fprintf('  [cache] %s (N=%d, M=%d) loaded\n', algo_name, curr_task_size, curr_vm_count);
                results.score(algo_idx,:) = S.scores;
                results.DI(algo_idx,:)    = S.DIs;
                results.RU(algo_idx,:)    = S.RUs;
                results.curve(algo_idx,:,:) = S.curves;
                results.run_time(algo_idx)  = mean(S.run_times);
                continue;
            end
        end

        fprintf('  Running %s (Task Size: %d, VM: %d)...\n', algo_name, curr_task_size, curr_vm_count);
        scores = zeros(1, params.num_runs);
        DIs    = zeros(1, params.num_runs);
        RUs    = zeros(1, params.num_runs);
        curves = zeros(params.num_runs, params.Max_iter);
        best_positions = zeros(params.num_runs, dim);
        run_times = zeros(1, params.num_runs);
        seeds_used = zeros(1, params.num_runs);

        for run = 1:params.num_runs
            % ===== 关键：每次运行前固定种子（共同随机数，跨算法/跨场景一致）=====
            seed = get_run_seed(params.seed_base, size_idx, run);
            rng(seed, 'twister');
            seeds_used(run) = seed;

            t_run = tic;
            [bestfit, bestpos, curve] = algo_fun(params.N, params.Max_iter, lb, ub, dim, fobj, tasks, vm_powers);
            run_times(run) = toc(t_run);

            scores(run) = bestfit;
            curves(run, :) = curve;
            best_positions(run, :) = bestpos;

            [di_val, ru_val] = compute_indicators(bestpos, tasks, vm_powers);
            DIs(run) = di_val;
            RUs(run) = ru_val;
        end

        % ---------- 每个(规模,VM,算法)的 20 次独立运行原始结果落盘 ----------
        seed_base = params.seed_base; %#ok<NASGU>
        save(raw_file, 'scores', 'DIs', 'RUs', 'curves', 'best_positions', ...
            'run_times', 'seeds_used', 'algo_name', 'curr_task_size', 'curr_vm_count', 'seed_base');

        results.score(algo_idx,:) = scores;
        results.DI(algo_idx,:)    = DIs;
        results.RU(algo_idx,:)    = RUs;
        results.curve(algo_idx,:,:) = curves;
        results.run_time(algo_idx)  = mean(run_times);
    end

    stats = calc_statistics(results, algo_config.count, params.num_runs);

    results_all.score(:, :, size_idx) = results.score;
    results_all.DI(:, :, size_idx)   = results.DI;
    results_all.RU(:, :, size_idx)   = results.RU;
    results_all.curve(:, :, :, size_idx) = results.curve;
    results_all.run_time(:, size_idx) = results.run_time;
    stats_all(:, :, size_idx) = stats;

    % 每个规模的逐run汇总 CSV（6算法 x 20run，方便后续修改/核对）
    save_runs_csv(results, params, algo_config, Function_name, curr_task_size);

    plot_convergence_curve(results, stats, params, algo_config, Function_name, curr_task_size, curr_vm_count);
    plot_boxplot(results, params, algo_config, Function_name, curr_task_size, curr_vm_count);
    save_latex_table(stats, params, algo_config, Function_name, curr_task_size, curr_vm_count);

    if size_idx == num_sizes
        plot_rank_mean_all(stats_all, params, algo_config, Function_name);
        plot_rank_std_all(stats_all, params, algo_config, Function_name);
        plot_runtime_tasks_all(results_all.run_time, params, algo_config, Function_name);
    end

    % 每完成一个规模就保存一次总结果（防中断丢失）
    save(fullfile(params.output_path, sprintf('results_all_%s_variable.mat', Function_name)), ...
        'results_all', 'stats_all', 'params', 'algo_config', '-v7.3');
end

print_console_results_all(stats_all, algo_config, params.task_sizes);
save_latex_table_all(stats_all, params, algo_config, Function_name);

%% ===================== DI / RU 均值输出、LaTeX 存储、曲线绘制 =====================
mean_DI = squeeze(mean(results_all.DI, 2));
mean_RU = squeeze(mean(results_all.RU, 2));

fprintf('\n--- Mean DI ---\n');
for i=1:algo_config.count
    fprintf('%10s: ',algo_config.names{i});
    for s=1:length(params.task_sizes)
        fprintf('%.4f ',mean_DI(i,s));
    end
    fprintf('\n');
end

fprintf('\n--- Mean RU (%%) ---\n');
for i=1:algo_config.count
    fprintf('%10s: ',algo_config.names{i});
    for s=1:length(params.task_sizes)
        fprintf('%.2f ',mean_RU(i,s));
    end
    fprintf('\n');
end

save_latex_table_all_DI(mean_DI, params, algo_config, Function_name);
save_latex_table_all_RU(mean_RU, params, algo_config, Function_name);

plot_DI_curve(mean_DI, params, algo_config, Function_name);
plot_RU_curve(mean_RU, params, algo_config, Function_name);

%% ===================== 统计检验（Friedman + Nemenyi + Wilcoxon + CI）=====================
fprintf('\n=============================================\n');
fprintf('Statistical Testing (Friedman + Nemenyi + Wilcoxon + CI)\n');
fprintf('=============================================\n');

run_statistical_tests(results_all, params, algo_config, Function_name);

% 最终总结果（含 params / algo_config，供 recompute_statistics_variable.m 使用）
save(fullfile(params.output_path, sprintf('results_all_%s_variable.mat', Function_name)), ...
    'results_all', 'stats_all', 'params', 'algo_config', '-v7.3');

fprintf('\n=============================================\n');
fprintf('All experiments completed! Results saved to:\n%s\n', params.output_path);
fprintf('=============================================\n');
diary off;

%% ===================== 基础工具子函数 =====================
function results = init_results(algo_count, num_runs, max_iter)
    results.score = zeros(algo_count, num_runs);
    results.DI    = zeros(algo_count, num_runs);
    results.RU    = zeros(algo_count, num_runs);
    results.curve = zeros(algo_count, num_runs, max_iter);
    results.run_time = zeros(1, algo_count);
end

function [tasks, vm_powers] = load_dataset(task_count, vm_count, params)
    % 优先读真实 GoCJ 文件；缺失时用“确定性种子”生成，保证任意脚本重复得到同一数据
    % 注：N=500 -> M=50 与 Fixed 场景读取/生成完全相同的文件，数据逐位一致
    ds_dir = fullfile(params.output_path, 'datasets_used');
    task_file = sprintf('GoCJ_Dataset_%d.txt', task_count);
    vm_file   = sprintf('vm_powers_%d.txt', vm_count);
    if exist(task_file, 'file') && exist(vm_file, 'file')
        tasks = readmatrix(task_file)';
        vm_powers = readmatrix(vm_file);
        fprintf('  Dataset: loaded from %s / %s\n', task_file, vm_file);
    else
        % 确定性 fallback：种子只由 (task_count, vm_count) 决定
        ds_seed = 900000 + task_count * 10 + vm_count;
        rng(ds_seed, 'twister');
        tasks = rand(1, task_count) * (900000 - 15000) + 15000;
        vm_powers = rand(1, vm_count) * (4000 - 100) + 100;
        fprintf(2, '  [警告] 未找到 %s / %s，已用种子 %d 生成替代数据并保存。\n', ...
            task_file, vm_file, ds_seed);
    end
    % 落盘本次实验实际使用的数据集（消融/敏感性脚本复制此目录即可对齐）
    writematrix(tasks',  fullfile(ds_dir, sprintf('tasks_N%d_M%d.txt', task_count, vm_count)));
    writematrix(vm_powers', fullfile(ds_dir, sprintf('vm_powers_N%d_M%d.txt', task_count, vm_count)));
end

function stats = calc_statistics(results, algo_count, num_runs)
    stats = zeros(algo_count, 5);
    for i = 1:algo_count
        run_scores = results.score(i,:);
        stats(i,1) = min(run_scores);
        stats(i,2) = max(run_scores);
        stats(i,3) = mean(run_scores);
        stats(i,4) = std(run_scores);
        stats(i,5) = results.run_time(i);
    end
end

%% ===================== 逐 run 结果 CSV（每个规模一张，6算法x20run）=====================
function save_runs_csv(results, params, algo_config, func_name, curr_task_size)
    run_col = (1:params.num_runs)';
    % makespan
    T = array2table([run_col, results.score'], ...
        'VariableNames', [{'run'}, algo_config.names]);
    writetable(T, fullfile(params.output_path, 'stats', ...
        sprintf('runs_score_%s_N%d.csv', func_name, curr_task_size)));
    % DI
    T = array2table([run_col, results.DI'], ...
        'VariableNames', [{'run'}, algo_config.names]);
    writetable(T, fullfile(params.output_path, 'stats', ...
        sprintf('runs_DI_%s_N%d.csv', func_name, curr_task_size)));
    % RU
    T = array2table([run_col, results.RU'], ...
        'VariableNames', [{'run'}, algo_config.names]);
    writetable(T, fullfile(params.output_path, 'stats', ...
        sprintf('runs_RU_%s_N%d.csv', func_name, curr_task_size)));
end

%% ===================== DI / RU 计算（与 F24 解码完全一致）=====================
function [DI, RU] = compute_indicators(x, tasks, vm_powers)
    dim = length(x);
    N = length(vm_powers);
    x_clamped = max(min(x, 1), 0);
    vm_idx = floor(x_clamped * N) + 1;
    vm_idx = max(min(vm_idx, N), 1);
    T_time = zeros(1, N);
    for i = 1:N
        task_ids = (vm_idx == i);
        T_time(i) = sum(tasks(task_ids)) / vm_powers(i);
    end
    VM_max = max(T_time);
    VM_min = min(T_time);
    VM_avg = mean(T_time);
    DI = (VM_max - VM_min) / VM_avg;
    total_load = sum(T_time);
    makespan = max(T_time);
    RU = total_load / (makespan * N) * 100;
end

%% ===================== 内置 F24 备份（与 Get_Functions_details 中一致）=====================
function o = F24_local(x, tasks, vm_powers)
    dim = length(x);
    N = length(vm_powers);
    x_clamped = max(min(x, 1), 0);
    vm_idx = floor(x_clamped * N) + 1;
    vm_idx = max(min(vm_idx, N), 1);
    T_time = zeros(1, N);
    for i = 1:N
        task_ids = (vm_idx == i);
        T_time(i) = sum(tasks(task_ids)) / vm_powers(i);
    end
    o = max(T_time);
end

%% ===================== 辅助函数 =====================
function out = ternary(cond, a, b)
    if cond
        out = a;
    else
        out = b;
    end
end

%% ===================== 收敛曲线 =====================
function plot_convergence_curve(results, stats, params, algo_config, func_name, task_size, vm_count)
    n_al = algo_config.count;
    curve_avg = squeeze(mean(results.curve, 2));

    fig = figure('Units','inches','Position',[1 1 3.0 2.0],'Color','w', 'Visible','off');

    hold on; grid on; box on;
    idx = round(linspace(1, params.Max_iter, 20));

    for i = 1:n_al
        semilogy(idx, curve_avg(i,idx), ...
            'Color',algo_config.colors{i}, ...
            'Marker',algo_config.markers{i}, ...
            'LineWidth',1.0, ...
            'MarkerSize',3.0);
    end

    set(gca,'FontName',params.IEEE_font,'FontSize',8);
    xlabel('Iteration','FontSize',9);
    ylabel('Makespan (s)','FontSize',9);

    xticks(linspace(0, params.Max_iter, 6));

    legend(algo_config.names, ...
           'Location','best', ...
           'FontSize',7, ...
           'Interpreter','none');

    title(sprintf('Convergence Curve (Task: %d, VM: %d)', task_size, vm_count), 'FontSize', 9);

    axis tight;
    set(gca,'LooseInset',get(gca,'TightInset'));

    base = sprintf('conv_%s_task%d_vm%d', func_name, task_size, vm_count);
    print(fig, '-depsc', fullfile(params.output_path, [base, '.eps']));
    print(fig, '-dpng', '-r300', fullfile(params.output_path, [base, '.png']));
    savefig(fig, fullfile(params.output_path, [base, '.fig']));

    close(fig);
end

%% ===================== 箱线图 =====================
function plot_boxplot(results, params, algo_config, func_name, task_size, vm_count)
    fig = figure('Units','inches','Position',[1 1 3.0 2.0],'Color','w', 'Visible','off');

    boxplot(results.score','Labels',algo_config.names,'BoxStyle','outline');

    set(gca,'FontName',params.IEEE_font,'FontSize',8);
    ylabel('Makespan (s)','FontSize',9);
    set(gca,'YScale','log');
    grid on; box on;
    set(gca, 'XTickLabelRotation', 30);

    axis tight;
    set(gca,'LooseInset',get(gca,'TightInset'));

    base = sprintf('box_%s_task%d_vm%d',func_name,task_size,vm_count);
    print(fig,'-depsc',fullfile(params.output_path,[base,'.eps']));
    print(fig,'-dpng','-r300',fullfile(params.output_path,[base,'.png']));
    savefig(fig, fullfile(params.output_path,[base,'.fig']));
    close(fig);
end

%% ===================== 均值排名图 ======================
function plot_rank_mean_all(stats_all, params, algo_config, func_name)
    num_ds = size(stats_all,3);
    num_al = algo_config.count;
    rk = zeros(num_ds,num_al);
    for i=1:num_ds
        [~,idx] = sort(stats_all(:,3,i));
        rk(i,idx) = 1:num_al;
    end
    fig = figure('Units','inches','Position',[1 1 3.5 2.8],'Color','w', 'Visible','off');
    bar(rk','FaceAlpha',0.8); grid on;
    set(gca,'FontName',params.IEEE_font,'FontSize',8);
    ylabel('Rank (Lower=Better)','FontSize',9);

    legend(arrayfun(@(x)sprintf('%d',x),params.task_sizes,'UniformOutput',false), ...
           'Location','southoutside','Orientation','horizontal', ...
           'NumColumns',5,'FontSize',6,'Interpreter','none');

    set(gca, 'XTick', 1:num_al, ...
             'XTickLabel', algo_config.names, ...
             'XTickLabelRotation', 30, ...
             'TickLabelInterpreter', 'none');

    axis tight; set(gca,'LooseInset',get(gca,'TightInset'));
    base = sprintf('rank_mean_%s_vm10',func_name);
    print(fig,'-depsc',fullfile(params.output_path,[base,'.eps']));
    print(fig,'-dpng','-r300',fullfile(params.output_path,[base,'.png']));
    savefig(fig, fullfile(params.output_path,[base,'.fig']));
    close(fig);
end

%% ===================== 标准差排名图 ======================
function plot_rank_std_all(stats_all, params, algo_config, func_name)
    num_ds = size(stats_all,3);
    num_al = algo_config.count;
    rk = zeros(num_ds,num_al);
    for i=1:num_ds
        [~,idx] = sort(stats_all(:,4,i));
        rk(i,idx) = 1:num_al;
    end
    fig = figure('Units','inches','Position',[1 1 3.5 2.8],'Color','w', 'Visible','off');
    bar(rk','FaceAlpha',0.8); grid on;
    set(gca,'FontName',params.IEEE_font,'FontSize',8);
    ylabel('Rank (Lower=Better)','FontSize',9);

    legend(arrayfun(@(x)sprintf('%d',x),params.task_sizes,'UniformOutput',false), ...
           'Location','southoutside','Orientation','horizontal', ...
           'NumColumns',5,'FontSize',6,'Interpreter','none');

    set(gca, 'XTick', 1:num_al, ...
             'XTickLabel', algo_config.names, ...
             'XTickLabelRotation', 30, ...
             'TickLabelInterpreter', 'none');

    axis tight; set(gca,'LooseInset',get(gca,'TightInset'));
    base = sprintf('rank_std_%s_vm10',func_name);
    print(fig,'-depsc',fullfile(params.output_path,[base,'.eps']));
    print(fig,'-dpng','-r300',fullfile(params.output_path,[base,'.png']));
    savefig(fig, fullfile(params.output_path,[base,'.fig']));
    close(fig);
end

%% ===================== 运行时间图 =====================
function plot_runtime_tasks_all(run_time_all, params, algo_config, func_name)
    T = params.task_sizes;
    fig = figure('Units','inches','Position',[1 1 3.5 2.8],'Color','w', 'Visible','off');
    hold on; grid on;
    for i=1:algo_config.count
        plot(T, run_time_all(i,:), ...
            'Color',algo_config.colors{i},'Marker',algo_config.markers{i}, ...
            'LineWidth',1,'MarkerSize',3);
    end

    set(gca,'FontName',params.IEEE_font,'FontSize',8);
    xlabel('Tasks','FontSize',9);
    ylabel('Runtime (s)','FontSize',9);
    legend(algo_config.names,'FontSize',6,'Interpreter','none');

    axis tight; set(gca,'LooseInset',get(gca,'TightInset'));
    base = sprintf('runtime_%s_vm10',func_name);
    print(fig,'-depsc',fullfile(params.output_path,[base,'.eps']));
    print(fig,'-dpng','-r300',fullfile(params.output_path,[base,'.png']));
    savefig(fig, fullfile(params.output_path,[base,'.fig']));
    close(fig);
end

%% ===================== LaTeX 表格（修正原脚本单反斜杠 \b 被当退格符的问题）=====================
function save_latex_table(stats, params, algo_config, func_name, task_size, vm_count)
    f = fopen(fullfile(params.output_path,sprintf('res_%s_task%d_vm%d.tex',func_name,task_size,vm_count)),'w');
    fprintf(f,'\\begin{table}[htbp]\\centering\\caption{Results (Task:%d,VM:%d)}\n',task_size,vm_count);
    fprintf(f,'\\begin{tabular}{|c|c|c|c|c|c|}\\hline\nAlgorithm & Best & Worst & Mean & Std & Time\\\\\\hline\n');
    for i=1:algo_config.count
        fprintf(f,'%s & %.2e & %.2e & %.2e & %.2e & %.2f\\\\\\hline\n',...
            algo_config.names{i},stats(i,1),stats(i,2),stats(i,3),stats(i,4),stats(i,5));
    end
    fprintf(f,'\\end{tabular}\\end{table}\n');
    fclose(f);
end

function save_latex_table_all(stats_all, params, algo_config, func_name)
    f = fopen(fullfile(params.output_path,sprintf('res_all_%s_vm10.tex',func_name)),'w');
    fprintf(f,'\\begin{table*}[htbp]\\centering\\caption{All Tasks (VM=10\\%%)}\n');
    fprintf(f,'\\resizebox{\\linewidth}{!}{\\begin{tabular}{|c|');
    for s=1:length(params.task_sizes), fprintf(f,'c'); end
    fprintf(f,'|}\\hline\nAlgorithm');
    for s=1:length(params.task_sizes), fprintf(f,'&%d',params.task_sizes(s)); end
    fprintf(f,'\\\\\\hline\n');
    for i=1:algo_config.count
        fprintf(f,'%s',algo_config.names{i});
        for s=1:length(params.task_sizes)
            fprintf(f,'&%.2e',stats_all(i,3,s));
        end
        fprintf(f,'\\\\\\hline\n');
    end
    fprintf(f,'\\end{tabular}}\\end{table*}\n');
    fclose(f);
end

function print_console_results_all(stats_all, algo_config, task_sizes)
    fprintf('\n--- Mean Results ---\n');
    for i=1:algo_config.count
        fprintf('%10s: ',algo_config.names{i});
        for s=1:length(task_sizes)
            fprintf('%.2f ',stats_all(i,3,s));
        end
        fprintf('\n');
    end
end

%% ===================== DI 曲线 =====================
function plot_DI_curve(mean_DI, params, algo_config, func_name)
    T = params.task_sizes;
    fig = figure('Units','inches','Position',[1 1 3.0 2.0],'Color','w', 'Visible','off');
    hold on; grid on;
    for i=1:algo_config.count
        plot(T, mean_DI(i,:), ...
            'Color',algo_config.colors{i},'Marker',algo_config.markers{i}, ...
            'LineWidth',1,'MarkerSize',3);
    end
    set(gca,'FontName',params.IEEE_font,'FontSize',8);
    xlabel('Number of Tasks','FontSize',9);
    ylabel('DI','FontSize',9);
    legend(algo_config.names,'FontSize',6,'Interpreter','none','Location','best');
    axis tight;
    set(gca,'LooseInset',get(gca,'TightInset'));

    eps_filename = fullfile(params.output_path, sprintf('DI_%s_vm10.eps', func_name));
    png_filename = fullfile(params.output_path, sprintf('DI_%s_vm10.png', func_name));
    fig_filename = fullfile(params.output_path, sprintf('DI_%s_vm10.fig', func_name));

    print(fig, '-depsc', eps_filename);
    print(fig, '-dpng', '-r300', png_filename);
    savefig(fig, fig_filename);
    close(fig);
end

%% ===================== RU 曲线 =====================
function plot_RU_curve(mean_RU, params, algo_config, func_name)
    T = params.task_sizes;
    fig = figure('Units','inches','Position',[1 1 3.0 2.0],'Color','w', 'Visible','off');
    hold on; grid on;
    for i=1:algo_config.count
        plot(T, mean_RU(i,:), ...
            'Color',algo_config.colors{i},'Marker',algo_config.markers{i}, ...
            'LineWidth',1,'MarkerSize',3);
    end
    set(gca,'FontName',params.IEEE_font,'FontSize',8);
    xlabel('Number of Tasks','FontSize',9);
    ylabel('RU (%)','FontSize',9);
    legend(algo_config.names,'FontSize',6,'Interpreter','none','Location','best');
    axis tight;
    set(gca,'LooseInset',get(gca,'TightInset'));

    eps_filename = fullfile(params.output_path, sprintf('RU_%s_vm10.eps', func_name));
    png_filename = fullfile(params.output_path, sprintf('RU_%s_vm10.png', func_name));
    fig_filename = fullfile(params.output_path, sprintf('RU_%s_vm10.fig', func_name));

    print(fig, '-depsc', eps_filename);
    print(fig, '-dpng', '-r300', png_filename);
    savefig(fig, fig_filename);
    close(fig);
end

%% ===================== DI / RU 汇总 LaTeX 表（同样修正单反斜杠问题）=====================
function save_latex_table_all_DI(mean_DI, params, algo_config, func_name)
    f = fopen(fullfile(params.output_path,sprintf('DI_all_%s_vm10.tex',func_name)),'w');
    fprintf(f,'\\begin{table*}[htbp]\\centering\\caption{DI All Tasks (VM=10\\%%)}\n');
    fprintf(f,'\\resizebox{\\linewidth}{!}{\\begin{tabular}{|c|');
    for s=1:length(params.task_sizes), fprintf(f,'c'); end
    fprintf(f,'|}\\hline\nAlgorithm');
    for s=1:length(params.task_sizes), fprintf(f,'&%d',params.task_sizes(s)); end
    fprintf(f,'\\\\\\hline\n');
    for i=1:algo_config.count
        fprintf(f,'%s',algo_config.names{i});
        for s=1:length(params.task_sizes)
            fprintf(f,'&%.4f',mean_DI(i,s));
        end
        fprintf(f,'\\\\\\hline\n');
    end
    fprintf(f,'\\end{tabular}}\\end{table*}\n');
    fclose(f);
end

function save_latex_table_all_RU(mean_RU, params, algo_config, func_name)
    f = fopen(fullfile(params.output_path,sprintf('RU_all_%s_vm10.tex',func_name)),'w');
    fprintf(f,'\\begin{table*}[htbp]\\centering\\caption{RU (%%) All Tasks (VM=10\\%%)}\n');
    fprintf(f,'\\resizebox{\\linewidth}{!}{\\begin{tabular}{|c|');
    for s=1:length(params.task_sizes), fprintf(f,'c'); end
    fprintf(f,'|}\\hline\nAlgorithm');
    for s=1:length(params.task_sizes), fprintf(f,'&%d',params.task_sizes(s)); end
    fprintf(f,'\\\\\\hline\n');
    for i=1:algo_config.count
        fprintf(f,'%s',algo_config.names{i});
        for s=1:length(params.task_sizes)
            fprintf(f,'&%.2f',mean_RU(i,s));
        end
        fprintf(f,'\\\\\\hline\n');
    end
    fprintf(f,'\\end{tabular}}\\end{table*}\n');
    fclose(f);
end
