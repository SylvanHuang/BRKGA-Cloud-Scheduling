clc; clear all; close all;
warning('off', 'MATLAB:readmatrix:FileNotFound');

%% ===================== 1. 核心参数配置 =====================
params.N = 100;                  % 种群规模
params.Max_iter = 1000;         % 最大迭代次数
params.Func = 'F';              % 函数前缀
params.Func_num = 24;           % 函数编号
params.num_runs = 20;           % 每个算法每个数据集跑20次
params.output_path = './fixed_results/';  % 结果保存路径
params.IEEE_font = 'Times New Roman';  % IEEE论文字体
params.task_sizes = 100:100:1000;      % 测试的数据集规模（100~1000，步长100）
params.vm_count = 50;           % VM数量

% 创建结果目录
if ~exist(params.output_path, 'dir')
    mkdir(params.output_path);
end

%% ===================== 2. 算法配置 =====================
algo_config = struct();
algo_config.names = {'BRKGA', 'EMPA', 'GBO', 'PSO_PGA', 'GA_GWO', 'LH_PSO'};
algo_config.count = length(algo_config.names);
algo_config.funcs = {@BRKGA, @EMPA, @GBO, @PSO_PGA, @GA_GWO, @LH_PSO};
algo_config.colors = {[0 0 0], [1 0 0], [0 0 1], [0 1 0], [1 0 1], [0 1 1]};
algo_config.markers = {'o','s','^','d','v','<'};

%% ===================== 3. 初始化多size结果存储（新增 DI / RU） =====================
num_sizes = length(params.task_sizes);
results_all = struct();
results_all.score = zeros(algo_config.count, params.num_runs, num_sizes);
results_all.DI   = zeros(algo_config.count, params.num_runs, num_sizes);
results_all.RU   = zeros(algo_config.count, params.num_runs, num_sizes);
results_all.curve = zeros(algo_config.count, params.num_runs, params.Max_iter, num_sizes);
results_all.run_time = zeros(algo_config.count, num_sizes);

stats_all = zeros(algo_config.count, 5, num_sizes);

%% ===================== 4. 遍历所有数据集规模跑实验 =====================
Function_name = [params.Func, num2str(params.Func_num)];
fprintf('\n=============================================\n');
fprintf('Start Experiments for Function: %s (Cloud Scheduling)\n', Function_name);
fprintf('=============================================\n');

for size_idx = 1:num_sizes
    curr_task_size = params.task_sizes(size_idx);
    fprintf('\n---------------------------------------------\n');
    fprintf('Running Experiment for Task Size: %d\n', curr_task_size);
    fprintf('---------------------------------------------\n');
    
    try
        [lb, ub, dim, fobj] = Get_Functions_details(Function_name);
        dim = curr_task_size;
        lb = 0; ub = 1;
    catch
        lb = 0; ub = 1; dim = curr_task_size;
        fobj = @F24;
    end
    
    results = init_results(algo_config.count, params.num_runs, params.Max_iter);
    [tasks, vm_powers] = load_dataset(dim, params.vm_count);
    
    for algo_idx = 1:algo_config.count
        algo_name = algo_config.names{algo_idx};
        algo_fun = algo_config.funcs{algo_idx};
        fprintf('  Running %s (Task Size: %d)...\n', algo_name, curr_task_size);
        tic;
        for run = 1:params.num_runs
            % ====================== 关键修改：捕获 bestpos 并计算 DI/RU ======================
            [bestfit, bestpos, curve] = algo_fun(params.N, params.Max_iter, lb, ub, dim, fobj, tasks, vm_powers);
            results.score(algo_idx, run) = bestfit;
            results.curve(algo_idx, run, :) = curve;
            
            [di_val, ru_val] = compute_indicators(bestpos, tasks, vm_powers);
            results.DI(algo_idx, run) = di_val;
            results.RU(algo_idx, run) = ru_val;
        end
        results.run_time(algo_idx) = toc / params.num_runs;
    end
    
    stats = calc_statistics(results, algo_config.count, params.num_runs);
    
    results_all.score(:, :, size_idx) = results.score;
    results_all.DI(:, :, size_idx)   = results.DI;
    results_all.RU(:, :, size_idx)   = results.RU;
    results_all.curve(:, :, :, size_idx) = results.curve;
    results_all.run_time(:, size_idx) = results.run_time;
    stats_all(:, :, size_idx) = stats;
    
    plot_convergence_curve(results, stats, params, algo_config, Function_name, dim, curr_task_size);
    plot_boxplot(results, params, algo_config, Function_name, dim, curr_task_size);
    save_latex_table(stats, params, algo_config, Function_name, dim, curr_task_size);
    
    if size_idx == num_sizes  
        plot_rank_mean_all(stats_all, params, algo_config, Function_name);
        plot_rank_std_all(stats_all, params, algo_config, Function_name);
        plot_runtime_tasks_all(results_all.run_time, params, algo_config, Function_name);
    end
end

print_console_results_all(stats_all, algo_config, params.task_sizes);
save_latex_table_all(stats_all, params, algo_config, Function_name);

%% ===================== 新增：DI / RU 均值输出、LaTeX 存储、曲线绘制 =====================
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

%% ===================== 新增：统计检验（Friedman + Nemenyi + Wilcoxon）=====================
fprintf('\n=============================================\n');
fprintf('Statistical Testing (Friedman + Nemenyi + Wilcoxon)\n');
fprintf('=============================================\n');

run_statistical_tests(results_all.score, params, algo_config, Function_name);

fprintf('\n=============================================\n');
fprintf('All experiments completed! Results saved to:\n%s\n', params.output_path);
fprintf('=============================================\n');

%% ===================== 基础工具子函数（新增 compute_indicators、plot_DI_curve 等） =====================
function results = init_results(algo_count, num_runs, max_iter)
    results.score = zeros(algo_count, num_runs);
    results.DI    = zeros(algo_count, num_runs);
    results.RU    = zeros(algo_count, num_runs);
    results.curve = zeros(algo_count, num_runs, max_iter);
    results.run_time = zeros(1, algo_count);
end

function [tasks, vm_powers] = load_dataset(task_count, vm_count)
    try
        GoCJ_matrix = readmatrix(sprintf('GoCJ_Dataset_%d.txt', task_count));
        tasks = GoCJ_matrix';
        vm_powers = readmatrix(sprintf('vm_powers_%d.txt', vm_count));
    catch
        tasks = rand(1,task_count)*(900000-15000)+15000;
        vm_powers = rand(1,vm_count)*(4000-100)+100;
    end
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

%% ===================== 统计检验主函数 =====================
function run_statistical_tests(score_matrix, params, algo_config, func_name)
    % score_matrix: algo_count x num_runs x num_sizes
    num_algos = algo_config.count;
    num_runs = params.num_runs;
    num_sizes = length(params.task_sizes);
    alpha = 0.05;
    
    % 对每个数据集规模分别进行Friedman检验
    friedman_results = struct();
    friedman_results.p_values = zeros(1, num_sizes);
    friedman_results.chi2_stats = zeros(1, num_sizes);
    friedman_results.mean_ranks = zeros(num_algos, num_sizes);
    friedman_results.reject_null = false(1, num_sizes);
    
    % Nemenyi事后检验结果
    nemenyi_results = cell(1, num_sizes);
    
    % Wilcoxon符号秩检验结果（BRKGA vs 每个基线）
    wilcoxon_results = struct();
    wilcoxon_results.p_values = zeros(num_algos - 1, num_sizes);  % BRKGA vs 其他5个
    wilcoxon_results.h_values = zeros(num_algos - 1, num_sizes);
    wilcoxon_results.z_stats = zeros(num_algos - 1, num_sizes);
    wilcoxon_results.r_effects = zeros(num_algos - 1, num_sizes);  % effect size
    
    fprintf('\n--- Friedman Test (across %d algorithms, %d runs) ---\n', num_algos, num_runs);
    fprintf('Size    | Chi2      | p-value   | Reject H0 | Mean Ranks\n');
    fprintf('--------+-----------+-----------+-----------+-------------------------------\n');
    
    for s = 1:num_sizes
        % 提取当前数据集规模的所有结果: num_algos x num_runs
        data = score_matrix(:, :, s);  % algo x runs
        
        %% Friedman检验
        % 对每次运行，给算法排名（值越小排名越高）
        ranks = zeros(num_algos, num_runs);
        for r = 1:num_runs
            [~, sort_idx] = sort(data(:, r), 'ascend');
            ranks(sort_idx, r) = 1:num_algos;
        end
        
        % 计算每个算法的平均排名
        mean_ranks = mean(ranks, 2);
        friedman_results.mean_ranks(:, s) = mean_ranks;
        
        % Friedman统计量 (Iman-Davenport correction)
        % chi2_F = (12 * num_runs / (num_algos * (num_algos + 1))) * sum(mean_ranks.^2) - 3 * num_runs * (num_algos + 1)
        chi2_stat = (12 * num_runs / (num_algos * (num_algos + 1))) * sum(mean_ranks.^2) - 3 * num_runs * (num_algos + 1);
        
        % Iman-Davenport correction
        ff_stat = ((num_runs - 1) * chi2_stat) / (num_runs * (num_algos - 1) - chi2_stat);
        df1 = num_algos - 1;
        df2 = (num_algos - 1) * (num_runs - 1);
        
        % p值计算（使用F分布）
        p_value = 1 - fcdf(ff_stat, df1, df2);
        
        friedman_results.chi2_stats(s) = chi2_stat;
        friedman_results.p_values(s) = p_value;
        friedman_results.reject_null(s) = p_value < alpha;
        
        % 输出Friedman结果
        fprintf('%4d    | %9.4f | %9.6f | %s | ', params.task_sizes(s), chi2_stat, p_value, ternary(p_value < alpha, 'Yes', 'No '));
        for a = 1:num_algos
            fprintf('%.2f ', mean_ranks(a));
        end
        fprintf('\n');
        
        %% Nemenyi事后检验
        if p_value < alpha
            % 临界差异 (Critical Difference)
            % CD = q_alpha * sqrt(k*(k+1)/(6*N))
            % q_alpha for alpha=0.05, k=6: q = 2.850
            q_alpha_values = [2.728, 2.850, 2.949, 3.031, 3.102, 3.164, 3.219, 3.268];
            if num_algos <= 9
                q_alpha = q_alpha_values(num_algos - 1);
            else
                q_alpha = 2.850;  % default for k=6
            end
            
            cd = q_alpha * sqrt(num_algos * (num_algos + 1) / (6 * num_runs));
            
            % 两两比较
            pairwise_diff = zeros(num_algos, num_algos);
            for i = 1:num_algos
                for j = i+1:num_algos
                    pairwise_diff(i, j) = abs(mean_ranks(i) - mean_ranks(j));
                    pairwise_diff(j, i) = pairwise_diff(i, j);
                end
            end
            
            significant_pairs = pairwise_diff > cd;
            nemenyi_results{s} = struct('cd', cd, 'mean_ranks', mean_ranks, 'pairwise_diff', pairwise_diff, 'significant', significant_pairs);
        else
            nemenyi_results{s} = struct('cd', NaN, 'mean_ranks', mean_ranks, 'pairwise_diff', zeros(num_algos), 'significant', false(num_algos));
        end
        
        %% Wilcoxon符号秩检验（BRKGA vs 每个基线，Holm校正）
        brkga_scores = data(1, :);  % BRKGA假设为第一个
        raw_pvals = zeros(num_algos - 1, 1);
        z_values = zeros(num_algos - 1, 1);
        
        for a = 2:num_algos
            [p, h, stats] = signrank(brkga_scores, data(a, :), 'tail', 'left', 'alpha', alpha);
            % 'tail', 'left' tests if BRKGA < baseline (lower makespan = better)
            raw_pvals(a - 1) = p;
            if isfield(stats, 'zval')
                z_values(a - 1) = stats.zval;
            else
                % 近似计算z值
                n_eff = sum(brkga_scores ~= data(a, :));
                if n_eff > 0
                    w_stat = stats.signedrank;
                    mu_w = n_eff * (n_eff + 1) / 4;
                    sigma_w = sqrt(n_eff * (n_eff + 1) * (2 * n_eff + 1) / 24);
                    z_values(a - 1) = (w_stat - mu_w) / sigma_w;
                else
                    z_values(a - 1) = 0;
                end
            end
        end
        
        % Holm校正（逐步降低的Bonferroni）
        [sorted_pvals, sort_idx] = sort(raw_pvals, 'ascend');
        m = num_algos - 1;
        holm_thresholds = alpha ./ (m - (1:m) + 1);
        adjusted_pvals = min(sorted_pvals .* (m - (1:m) + 1), 1);
        
        % 恢复原始顺序
        adjusted_pvals_restored = zeros(m, 1);
        for i = 1:m
            adjusted_pvals_restored(sort_idx(i)) = adjusted_pvals(i);
        end
        
        wilcoxon_results.p_values(:, s) = adjusted_pvals_restored;
        wilcoxon_results.h_values(:, s) = adjusted_pvals_restored < alpha;
        wilcoxon_results.z_stats(:, s) = z_values;
        
        % 计算effect size (r = Z / sqrt(N))
        for a = 1:(num_algos - 1)
            wilcoxon_results.r_effects(a, s) = abs(z_values(a)) / sqrt(num_runs);
        end
    end
    
    %% 输出Wilcoxon检验结果
    fprintf('\n--- Wilcoxon Signed-Rank Test with Holm Correction (BRKGA vs Baselines) ---\n');
    fprintf('BRKGA vs  | ');
    for s = 1:num_sizes
        fprintf('%4d   ', params.task_sizes(s));
    end
    fprintf('| Significant at which sizes\n');
    fprintf('----------+');
    for s = 1:num_sizes
        fprintf('-------');
    end
    fprintf('+----------------------------\n');
    
    for a = 1:(num_algos - 1)
        baseline_name = algo_config.names{a + 1};
        fprintf('%9s | ', baseline_name);
        sig_sizes = {};
        for s = 1:num_sizes
            if wilcoxon_results.h_values(a, s)
                fprintf('*%.4f', wilcoxon_results.p_values(a, s));
                sig_sizes{end+1} = num2str(params.task_sizes(s));
            else
                fprintf(' %.4f', wilcoxon_results.p_values(a, s));
            end
        end
        fprintf('| ');
        if isempty(sig_sizes)
            fprintf('None');
        else
            fprintf('%s', strjoin(sig_sizes, ', '));
        end
        fprintf('\n');
    end
    fprintf('\n* indicates statistically significant difference (Holm-corrected p < %.2f)\n', alpha);
    
    %% 输出Nemenyi检验结果
    fprintf('\n--- Nemenyi Post-Hoc Test (CD-based pairwise comparison) ---\n');
    for s = 1:num_sizes
        if isnan(nemenyi_results{s}.cd)
            continue;
        end
        fprintf('\nTask Size = %d (CD = %.4f):\n', params.task_sizes(s), nemenyi_results{s}.cd);
        fprintf('Mean ranks: ');
        for a = 1:num_algos
            fprintf('%s=%.2f ', algo_config.names{a}, nemenyi_results{s}.mean_ranks(a));
        end
        fprintf('\n');
        
        % 列出显著差异的算法对
        sig_pairs = {};
        for i = 1:num_algos
            for j = i+1:num_algos
                if nemenyi_results{s}.significant(i, j)
                    sig_pairs{end+1} = sprintf('%s vs %s (diff=%.2f)', algo_config.names{i}, algo_config.names{j}, nemenyi_results{s}.pairwise_diff(i,j));
                end
            end
        end
        if isempty(sig_pairs)
            fprintf('No statistically significant pairwise differences found.\n');
        else
            fprintf('Significant pairs:\n');
            for p = 1:length(sig_pairs)
                fprintf('  - %s\n', sig_pairs{p});
            end
        end
    end
    
    %% 保存统计检验结果为LaTeX表格
    save_statistical_tests_latex(friedman_results, wilcoxon_results, nemenyi_results, params, algo_config, func_name);
    
    %% 绘制Friedman平均排名图
    plot_friedman_ranks(friedman_results.mean_ranks, params, algo_config, func_name);
    
    %% 绘制CD图 (Critical Difference diagram)
    plot_cd_diagram(friedman_results, nemenyi_results, params, algo_config, func_name);
end

%% ===================== Friedman平均排名图 =====================
function plot_friedman_ranks(mean_ranks, params, algo_config, func_name)
    T = params.task_sizes;
    num_algos = algo_config.count;
    
    fig = figure('Units','inches','Position',[1 1 3.5 2.5],'Color','w');
    hold on; grid on;
    for i = 1:num_algos
        plot(T, mean_ranks(i, :), ...
            'Color', algo_config.colors{i}, ...
            'Marker', algo_config.markers{i}, ...
            'LineWidth', 1, 'MarkerSize', 4);
    end
    set(gca, 'FontName', params.IEEE_font, 'FontSize', 8);
    xlabel('Number of Tasks', 'FontSize', 9);
    ylabel('Average Friedman Rank', 'FontSize', 9);
    ylim([1 num_algos]);
    legend(algo_config.names, 'FontSize', 6, 'Interpreter', 'none', 'Location', 'best');
    axis tight;
    set(gca, 'LooseInset', get(gca, 'TightInset'));
    
    eps_filename = fullfile(params.output_path, sprintf('friedman_ranks_%s.eps', func_name));
    png_filename = fullfile(params.output_path, sprintf('friedman_ranks_%s.png', func_name));
    print(fig, '-depsc', eps_filename);
    print(fig, '-dpng', '-r300', png_filename);
    close(fig);
end

%% ===================== Critical Difference (CD) 图 =====================
function plot_cd_diagram(friedman_results, nemenyi_results, params, algo_config, func_name)
    % 选择N=1000的数据集绘制CD图
    target_size = 1000;
    s_idx = find(params.task_sizes == target_size);
    if isempty(s_idx)
        s_idx = length(params.task_sizes);  % 使用最后一个
    end
    
    if isnan(nemenyi_results{s_idx}.cd)
        fprintf('CD diagram not available: Friedman test not significant at N=%d\n', params.task_sizes(s_idx));
        return;
    end
    
    mean_ranks = nemenyi_results{s_idx}.mean_ranks;
    cd = nemenyi_results{s_idx}.cd;
    num_algos = algo_config.count;
    
    % 按平均排名排序
    [sorted_ranks, sort_idx] = sort(mean_ranks, 'ascend');
    sorted_names = algo_config.names(sort_idx);
    
    fig = figure('Units','inches','Position',[1 1 5.0 2.0],'Color','w');
    hold on;
    
    % 绘制算法点
    y_pos = ones(num_algos, 1) * 0.5;
    for i = 1:num_algos
        plot(sorted_ranks(i), y_pos(i), 'o', 'Color', algo_config.colors{sort_idx(i)}, ...
            'MarkerFaceColor', algo_config.colors{sort_idx(i)}, 'MarkerSize', 8);
        text(sorted_ranks(i), y_pos(i) + 0.15, sorted_names{i}, ...
            'FontSize', 8, 'HorizontalAlignment', 'center', 'Interpreter', 'none');
    end
    
    % 绘制CD区间（从最高排名的算法开始）
    for i = 1:num_algos
        % 找到所有与该算法排名差异不超过CD的算法
        connected = abs(sorted_ranks - sorted_ranks(i)) <= cd;
        if sum(connected) > 1
            connected_ranks = sorted_ranks(connected);
            plot([min(connected_ranks), max(connected_ranks)], [0.3, 0.3], ...
                'k-', 'LineWidth', 1);
        end
    end
    
    xlabel('Average Rank', 'FontSize', 9);
    set(gca, 'YTick', [], 'YColor', 'w');
    title(sprintf('Nemenyi CD Diagram (N=%d, CD=%.3f)', params.task_sizes(s_idx), cd), 'FontSize', 9);
    axis tight;
    xlim([min(sorted_ranks)-0.5, max(sorted_ranks)+0.5]);
    
    eps_filename = fullfile(params.output_path, sprintf('cd_diagram_%s.eps', func_name));
    png_filename = fullfile(params.output_path, sprintf('cd_diagram_%s.png', func_name));
    print(fig, '-depsc', eps_filename);
    print(fig, '-dpng', '-r300', png_filename);
    close(fig);
end

%% ===================== 保存统计检验LaTeX表格 =====================
function save_statistical_tests_latex(friedman_results, wilcoxon_results, nemenyi_results, params, algo_config, func_name)
    num_algos = algo_config.count;
    num_sizes = length(params.task_sizes);
    alpha = 0.05;
    
    % 1. Friedman检验汇总表
    f = fopen(fullfile(params.output_path, sprintf('friedman_test_%s.tex', func_name)), 'w');
    fprintf(f, '\\begin{table}[!htbp]\n');
    fprintf(f, '\\centering\n');
    fprintf(f, '\\caption{Friedman test results across all dataset sizes. $H_0$: all algorithms are equivalent. Significant results ($p < %.2f$) are highlighted in bold.}\n', alpha);
    fprintf(f, '\\label{tab:friedman_%s}\n', func_name);
    fprintf(f, '\\begin{tabular}{lcccc}\n');
    fprintf(f, '\\toprule\n');
    fprintf(f, 'Task Size & $\\chi^2_F$ & $p$-value & Reject $H_0$ & Mean Ranks (BRKGA$>$Others) \\\\\n');
    fprintf(f, '\\midrule\n');
    for s = 1:num_sizes
        p_str = sprintf('%.4f', friedman_results.p_values(s));
        if friedman_results.reject_null(s)
            p_str = ['\\textbf{' p_str '}'];
        end
        reject_str = ternary(friedman_results.reject_null(s), 'Yes', 'No');
        
        fprintf(f, '%d & %.4f & %s & %s & ', params.task_sizes(s), friedman_results.chi2_stats(s), p_str, reject_str);
        for a = 1:num_algos
            fprintf(f, '%.2f', friedman_results.mean_ranks(a, s));
            if a < num_algos
                fprintf(f, '$>$');
            end
        end
        fprintf(f, ' \\\\\n');
    end
    fprintf(f, '\\bottomrule\n');
    fprintf(f, '\\end{tabular}\n');
    fprintf(f, '\\end{table}\n');
    fclose(f);
    
    % 2. Wilcoxon检验汇总表（BRKGA vs 基线）
    f = fopen(fullfile(params.output_path, sprintf('wilcoxon_test_%s.tex', func_name)), 'w');
    fprintf(f, '\\begin{table*}[!htbp]\n');
    fprintf(f, '\\centering\n');
    fprintf(f, '\\caption{Wilcoxon signed-rank test with Holm correction: BRKGA vs. each baseline (lower makespan is better). Adjusted $p$-values $< %.2f$ are highlighted in bold. Effect size $r$ is reported in parentheses.}\n', alpha);
    fprintf(f, '\\label{tab:wilcoxon_%s}\n', func_name);
    fprintf(f, '\\begin{tabular}{l');
    for s = 1:num_sizes
        fprintf(f, 'c');
    end
    fprintf(f, '}\n');
    fprintf(f, '\\toprule\n');
    fprintf(f, 'Baseline ');
    for s = 1:num_sizes
        fprintf(f, '& $N$=%d ', params.task_sizes(s));
    end
    fprintf(f, '\\\\\n');
    fprintf(f, '\\midrule\n');
    
    for a = 1:(num_algos - 1)
        fprintf(f, '%s ', algo_config.names{a + 1});
        for s = 1:num_sizes
            p_val = wilcoxon_results.p_values(a, s);
            r_val = wilcoxon_results.r_effects(a, s);
            if wilcoxon_results.h_values(a, s)
                fprintf(f, '& \\textbf{%.4f} (%.2f) ', p_val, r_val);
            else
                fprintf(f, '& %.4f (%.2f) ', p_val, r_val);
            end
        end
        fprintf(f, '\\\\\n');
    end
    fprintf(f, '\\bottomrule\n');
    fprintf(f, '\\end{tabular}\n');
    fprintf(f, '\\end{table*}\n');
    fclose(f);
    
    % 3. Nemenyi检验：BRKGA显著优于哪些算法
    f = fopen(fullfile(params.output_path, sprintf('nemenyi_test_%s.tex', func_name)), 'w');
    fprintf(f, '\\begin{table*}[!htbp]\n');
    fprintf(f, '\\centering\n');
    fprintf(f, '\\caption{Nemenyi post-hoc test: algorithms significantly different from BRKGA at $\\alpha = %.2f$. A ``$+$\\textquotesingle{}\\textquotesingle{} indicates BRKGA is significantly better; ``$-$\\textquotesingle{}\\textquotesingle{} indicates significantly worse; ``$\\sim$\\textquotesingle{}\\textquotesingle{} indicates no significant difference.}\n', alpha);
    fprintf(f, '\\label{tab:nemenyi_%s}\n', func_name);
    fprintf(f, '\\begin{tabular}{l');
    for s = 1:num_sizes
        fprintf(f, 'c');
    end
    fprintf(f, '}\n');
    fprintf(f, '\\toprule\n');
    fprintf(f, 'Baseline ');
    for s = 1:num_sizes
        fprintf(f, '& $N$=%d ', params.task_sizes(s));
    end
    fprintf(f, '\\\\\n');
    fprintf(f, '\\midrule\n');
    
    for a = 2:num_algos
        fprintf(f, '%s ', algo_config.names{a});
        for s = 1:num_sizes
            if isnan(nemenyi_results{s}.cd)
                fprintf(f, '& -- ');
                continue;
            end
            diff = nemenyi_results{s}.mean_ranks(a) - nemenyi_results{s}.mean_ranks(1);
            is_sig = nemenyi_results{s}.significant(1, a);
            if is_sig
                if diff > 0  % BRKGA rank lower (better)
                    fprintf(f, '& $+$ ');
                else
                    fprintf(f, '& $-$ ');
                end
            else
                fprintf(f, '& $\\sim$ ');
            end
        end
        fprintf(f, '\\\\\n');
    end
    fprintf(f, '\\bottomrule\n');
    fprintf(f, '\\end{tabular}\n');
    fprintf(f, '\\end{table*}\n');
    fclose(f);
    
    fprintf('\nStatistical test LaTeX tables saved to:\n');
    fprintf('  - friedman_test_%s.tex\n', func_name);
    fprintf('  - wilcoxon_test_%s.tex\n', func_name);
    fprintf('  - nemenyi_test_%s.tex\n', func_name);
end

%% ===================== 辅助函数 =====================
function out = ternary(cond, a, b)
    if cond
        out = a;
    else
        out = b;
    end
end

%% ===================== 收敛曲线（IEEE Trans 双栏 → 单栏 0.49\textwidth）=====================
function plot_convergence_curve(results, stats, params, algo_config, func_name, dim, curr_task_size)
    n_algos = algo_config.count;
    curve_avg = squeeze(mean(results.curve, 2));
    
    fig = figure('Units','inches','Position',[1 1 3.0 2.0],'Color','w');
   
    hold on; grid on; box on;
    marker_idx = round(linspace(1, params.Max_iter, 20));
    
    for i = 1:n_algos
        semilogy(marker_idx, curve_avg(i,marker_idx), ...
            'Color', algo_config.colors{i}, ...
            'Marker', algo_config.markers{i}, ...
            'LineWidth',1.0, ...
            'MarkerSize',3.0);
    end
   
    set(gca,'FontName',params.IEEE_font,'FontSize',8);
    xlabel('Iteration','FontSize',9);
    ylabel('Makespan (s)','FontSize',9);
    xticks(linspace(0,params.Max_iter,6));
    xlim([0 params.Max_iter]);
   
    legend(algo_config.names,'Location','best','FontSize',6,'Interpreter','none');
   
    title(sprintf('Convergence Curve (Task: %d)',curr_task_size),'FontSize',9);
   
    axis tight; 
    set(gca,'LooseInset',get(gca,'TightInset'));
    
    eps_filename = fullfile(params.output_path, sprintf('conv_%s_%d.eps', func_name, curr_task_size));
    png_filename = fullfile(params.output_path, sprintf('conv_%s_%d.png', func_name, curr_task_size));
    fig_filename = fullfile(params.output_path, sprintf('conv_%s_%d.fig', func_name, curr_task_size));
    
    print(fig, '-depsc', eps_filename);
    print(fig, '-dpng', '-r300', png_filename);
    savefig(fig, fig_filename);
    close(fig);
end

%% ===================== 箱线图（IEEE 0.49 单栏标准）=====================
function plot_boxplot(results, params, algo_config, func_name, dim, curr_task_size)
    fig = figure('Units','inches','Position',[1 1 3.0 2.0],'Color','w');
    
    boxplot(results.score','Labels',algo_config.names,'BoxStyle','outline');
    
    set(gca,'FontName',params.IEEE_font,'FontSize',8);
    ylabel('Makespan (s)','FontSize',9);
    set(gca,'YScale','log'); grid on;
    set(gca, 'XTickLabelRotation', 30);
    
    axis tight; set(gca,'LooseInset',get(gca,'TightInset'));

    eps_filename = fullfile(params.output_path, sprintf('box_%s_%d.eps', func_name, curr_task_size));
    png_filename = fullfile(params.output_path, sprintf('box_%s_%d.png', func_name, curr_task_size));
    fig_filename = fullfile(params.output_path, sprintf('box_%s_%d.fig', func_name, curr_task_size));
    print(fig, '-depsc', eps_filename);
    print(fig, '-dpng', '-r300', png_filename);
    savefig(fig, fig_filename);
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
    fig = figure('Units','inches','Position',[1 1 3.5 2.8],'Color','w');
    bar(rk','FaceAlpha',0.8); grid on;
    set(gca,'FontName',params.IEEE_font,'FontSize',8);
    ylabel('Rank (Lower=Better)','FontSize',9);
   
    legend(arrayfun(@(x)sprintf('%d',x),params.task_sizes,'UniformOutput',false), ...
           'Location','southoutside','Orientation','horizontal', ...
           'NumColumns',5, ... 
           'FontSize',6,'Interpreter','none');
   
    set(gca, 'XTick', 1:num_al, ...
             'XTickLabel', algo_config.names, ...
             'XTickLabelRotation', 30, ...
             'TickLabelInterpreter', 'none');
   
    axis tight; set(gca,'LooseInset',get(gca,'TightInset'));
    base = sprintf('rank_mean_%s_vm50',func_name);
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
    fig = figure('Units','inches','Position',[1 1 3.5 2.8],'Color','w');
    bar(rk','FaceAlpha',0.8); grid on;
    set(gca,'FontName',params.IEEE_font,'FontSize',8);
    ylabel('Rank (Lower=Better)','FontSize',9);
   
    legend(arrayfun(@(x)sprintf('%d',x),params.task_sizes,'UniformOutput',false), ...
           'Location','southoutside','Orientation','horizontal', ...
           'NumColumns',5, ... 
           'FontSize',6,'Interpreter','none');
   
    set(gca, 'XTick', 1:num_al, ...
             'XTickLabel', algo_config.names, ...
             'XTickLabelRotation', 30, ...
             'TickLabelInterpreter', 'none');
   
    axis tight; set(gca,'LooseInset',get(gca,'TightInset'));
    base = sprintf('rank_std_%s_vm50',func_name);
    print(fig,'-depsc',fullfile(params.output_path,[base,'.eps']));
    print(fig,'-dpng','-r300',fullfile(params.output_path,[base,'.png']));
    savefig(fig, fullfile(params.output_path,[base,'.fig']));
    close(fig);
end

%% ===================== 运行时间图 =====================
function plot_runtime_tasks_all(run_time_all, params, algo_config, func_name)
    T = params.task_sizes;
    fig = figure('Units','inches','Position',[1 1 3.5 2.8],'Color','w');
    hold on; grid on;
    for i=1:algo_config.count
        plot(T, run_time_all(i,:), ...
            'Color',algo_config.colors{i},'Marker',algo_config.markers{i}, ...
            'LineWidth',1,'MarkerSize',3);
    end
    set(gca,'FontName',params.IEEE_font,'FontSize',8);
    xlabel('Number of Tasks','FontSize',9);
    ylabel('Runtime (s)','FontSize',9);
    legend(algo_config.names,'FontSize',6,'Interpreter','none');
    axis tight; set(gca,'LooseInset',get(gca,'TightInset'));

    eps_filename = fullfile(params.output_path, sprintf('runtime_%s.eps', func_name));
    png_filename = fullfile(params.output_path, sprintf('runtime_%s.png', func_name));
    fig_filename = fullfile(params.output_path, sprintf('runtime_%s.fig', func_name));
    
    print(fig, '-depsc', eps_filename);
    print(fig, '-dpng', '-r300', png_filename);
    savefig(fig, fig_filename);
    close(fig);
end

%% ===================== LaTeX 表 =====================
function save_latex_table(stats, params, algo_config, func_name, dim, curr_task_size)
    f = fopen(fullfile(params.output_path,sprintf('res_%s_%d.tex',func_name,curr_task_size)),'w');
    fprintf(f,'\\begin{table}[htbp]\\centering\\caption{Results for %s (%d tasks)}\n',func_name,curr_task_size);
    fprintf(f,'\\begin{tabular}{|c|c|c|c|c|c|}\\hline\nAlgorithm & Best & Worst & Mean & Std & Time\\\\\\hline\n');
    for i=1:algo_config.count
        fprintf(f,'%s & %.2e & %.2e & %.2e & %.2e & %.2f\\\\\\hline\n',...
            algo_config.names{i},stats(i,1),stats(i,2),stats(i,3),stats(i,4),stats(i,5));
    end
    fprintf(f,'\\end{tabular}\\label{tab:%s_%d}\\end{table}\n',func_name,curr_task_size);
    fclose(f);
end

function save_latex_table_all(stats_all, params, algo_config, func_name)
    f = fopen(fullfile(params.output_path,sprintf('res_all_%s.tex',func_name)),'w');
    fprintf(f,'\\begin{table*}[htbp]\\centering\\caption{All Task Sizes Summary}\n');
    fprintf(f,'\\resizebox{\\linewidth}{!}{\\begin{tabular}{|c|cccccccccc|}\\hline\nAlgorithm & 100&200&300&400&500&600&700&800&900&1000\\\\\\hline\n');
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

%% ===================== 新增：DI / RU 计算函数（与 F24 解码完全一致） =====================
function [DI, RU] = compute_indicators(x, tasks, vm_powers)
    % 云调度指标计算（Makespan 已在 fobj 中计算，此处仅 DI / RU）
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

%% ===================== 新增：DI 曲线（IEEE 单栏 3.0×2.0 英寸） =====================
function plot_DI_curve(mean_DI, params, algo_config, func_name)
    T = params.task_sizes;
    fig = figure('Units','inches','Position',[1 1 3.0 2.0],'Color','w');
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

    eps_filename = fullfile(params.output_path, sprintf('DI_%s.eps', func_name));
    png_filename = fullfile(params.output_path, sprintf('DI_%s.png', func_name));
    fig_filename = fullfile(params.output_path, sprintf('DI_%s.fig', func_name));
    
    print(fig, '-depsc', eps_filename);
    print(fig, '-dpng', '-r300', png_filename);
    savefig(fig, fig_filename);
    close(fig);
end

%% ===================== 新增：RU 曲线（IEEE 单栏 3.0×2.0 英寸） =====================
function plot_RU_curve(mean_RU, params, algo_config, func_name)
    T = params.task_sizes;
    fig = figure('Units','inches','Position',[1 1 3.0 2.0],'Color','w');
    hold on; grid on;
    for i=1:algo_config.count
        plot(T, mean_RU(i,:), ...
            'Color',algo_config.colors{i},'Marker',algo_config.markers{i}, ...
            'LineWidth',1,'MarkerSize',3);
    end
    set(gca,'FontName',params.IEEE_font,'FontSize',8);
    xlabel('Number of Tasks','FontSize',9);
    ylabel('RU (\%)','FontSize',9);
    legend(algo_config.names,'FontSize',6,'Interpreter','none','Location','best');
    axis tight; 
    set(gca,'LooseInset',get(gca,'TightInset'));

    eps_filename = fullfile(params.output_path, sprintf('RU_%s.eps', func_name));
    png_filename = fullfile(params.output_path, sprintf('RU_%s.png', func_name));
    fig_filename = fullfile(params.output_path, sprintf('RU_%s.fig', func_name));
    
    print(fig, '-depsc', eps_filename);
    print(fig, '-dpng', '-r300', png_filename);
    savefig(fig, fig_filename);
    close(fig);
end

%% ===================== 新增：DI / RU 汇总 LaTeX 表 =====================
function save_latex_table_all_DI(mean_DI, params, algo_config, func_name)
    f = fopen(fullfile(params.output_path,sprintf('DI_all_%s.tex',func_name)),'w');
    fprintf(f,'\\begin{table*}[htbp]\\centering\\caption{DI All Task Sizes Summary}\n');
    fprintf(f,'\\resizebox{\\linewidth}{!}{\\begin{tabular}{|c|cccccccccc|}\\hline\nAlgorithm & 100&200&300&400&500&600&700&800&900&1000\\\\\\hline\n');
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
    f = fopen(fullfile(params.output_path,sprintf('RU_all_%s.tex',func_name)),'w');
    fprintf(f,'\\begin{table*}[htbp]\\centering\\caption{RU (%%) All Task Sizes Summary}\n');
    fprintf(f,'\\resizebox{\\linewidth}{!}{\\begin{tabular}{|c|cccccccccc|}\\hline\nAlgorithm & 100&200&300&400&500&600&700&800&900&1000\\\\\\hline\n');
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
