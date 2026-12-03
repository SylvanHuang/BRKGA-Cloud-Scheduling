%=======================================================================%
% run_statistical_tests.m                                               %
% 统计检验模块（函数文件，自包含，无需 Statistics Toolbox）              %
%-----------------------------------------------------------------------%
% 内容：                                                                %
%   1) Friedman 检验（并列取平均秩 + ties 校正；chi2_F；                 %
%      Iman-Davenport F_F 校正；Kendall's W 效应量）                     %
%   2) Nemenyi 事后检验（CD = q_alpha*sqrt(k(k+1)/(6Nb))，k=6 时        %
%      q=2.850, CD=1.686；并给出每对算法的 Nemenyi p 值）               %
%   3) Wilcoxon 符号秩检验（BRKGA vs 各基线，单侧，ties 校正 +           %
%      连续性校正）+ Holm 逐步校正（含单调性约束）+ 效应量 r             %
%   4) 95% 置信区间（t_{0.975,19} = 2.0930）                            %
%   5) PIR（Performance Improvement Ratio）                             %
% 输出：console + stats/*.csv + stats/*.tex + stats/stats_tests_*.mat   %
%       + CD 图 + Friedman 平均排名图                                    %
% 用法：run_statistical_tests(results_all, params, algo_config, 'F24')  %
%=======================================================================%
function run_statistical_tests(results_all, params, algo_config, func_name)
    score_matrix = results_all.score;   % algo x runs x sizes
    num_algos = algo_config.count;
    num_runs  = params.num_runs;
    num_sizes = length(params.task_sizes);
    alpha     = params.alpha;

    % 场景标识：fixed（M=50）/ variable（M=floor(0.1N)），决定 LaTeX 标签与 caption
    if ~isfield(params, 'scenario')
        params.scenario = 'fixed';
    end
    if strcmp(params.scenario, 'variable')
        scen_tex = 'variable VMs ($M=\lfloor 0.1N\rfloor$)';
    else
        scen_tex = 'fixed $M=50$ VMs';
    end

    outdir = fullfile(params.output_path, 'stats');
    if ~exist(outdir, 'dir'), mkdir(outdir); end

    %% ---------- 结果结构 ----------
    friedman = struct();
    friedman.p_values   = zeros(1, num_sizes);   % chi2 近似 p
    friedman.p_values_F = zeros(1, num_sizes);   % Iman-Davenport F 校正 p
    friedman.chi2_stats = zeros(1, num_sizes);
    friedman.FF_stats   = zeros(1, num_sizes);
    friedman.kendall_W  = zeros(1, num_sizes);
    friedman.mean_ranks = zeros(num_algos, num_sizes);
    friedman.reject_null = false(1, num_sizes);

    nemenyi = cell(1, num_sizes);                % 每规模: cd/mean_ranks/diff/sig/pmat

    wilcoxon = struct();                         % BRKGA(第1个) vs 其余
    wilcoxon.p_raw   = zeros(num_algos-1, num_sizes);
    wilcoxon.p_holm  = zeros(num_algos-1, num_sizes);
    wilcoxon.h_holm  = false(num_algos-1, num_sizes);
    wilcoxon.z_stats = zeros(num_algos-1, num_sizes);
    wilcoxon.r_effect = zeros(num_algos-1, num_sizes);

    ci95 = struct();                             % 95% CI
    ci95.half_width = zeros(num_algos, num_sizes);
    ci95.mean = zeros(num_algos, num_sizes);

    pir = zeros(num_algos-1, num_sizes);         % PIR: BRKGA vs 基线（基于均值）

    %% ---------- 逐规模计算 ----------
    fprintf('\n--- Friedman Test (k=%d algorithms, Nb=%d runs as blocks) ---\n', num_algos, num_runs);
    fprintf('Size  | chi2_F    | p(chi2)   | FF(Iman)  | p(FF)     | KendallW | Reject | MeanRanks\n');
    fprintf('------+-----------+-----------+-----------+-----------+----------+--------+------------------------\n');

    for s = 1:num_sizes
        data = score_matrix(:, :, s);            % algo x runs

        % --- Friedman ---
        [chi2, p_chi2, FF, p_F, R, W] = friedman_test(data);
        friedman.chi2_stats(s) = chi2;
        friedman.p_values(s)   = p_chi2;
        friedman.FF_stats(s)   = FF;
        friedman.p_values_F(s) = p_F;
        friedman.kendall_W(s)  = W;
        friedman.mean_ranks(:, s) = R;
        friedman.reject_null(s) = p_chi2 < alpha;

        fprintf('%5d | %9.4f | %9.2e | %9.4f | %9.2e | %8.4f | %6s | ', ...
            params.task_sizes(s), chi2, p_chi2, FF, p_F, W, ternary(p_chi2 < alpha, 'Yes', 'No'));
        fprintf('%.2f ', R); fprintf('\n');

        % --- Nemenyi ---
        nem = nemenyi_test(R, num_algos, num_runs, alpha);
        nemenyi{s} = nem;

        % --- Wilcoxon: BRKGA (第1个) vs 其余基线 ---
        raw_p = zeros(num_algos-1, 1);
        zvals = zeros(num_algos-1, 1);
        for a = 2:num_algos
            [p_l, z_l] = wilcoxon_left(data(1,:), data(a,:));   % H1: BRKGA < 基线
            raw_p(a-1) = p_l;
            zvals(a-1) = z_l;
        end
        adj_p = holm_adjust(raw_p);
        wilcoxon.p_raw(:, s)  = raw_p;
        wilcoxon.p_holm(:, s) = adj_p;
        wilcoxon.h_holm(:, s) = adj_p < alpha;
        wilcoxon.z_stats(:, s) = zvals;
        wilcoxon.r_effect(:, s) = abs(zvals) / sqrt(num_runs);

        % --- 95% CI ---
        for a = 1:num_algos
            x = data(a, :);
            ci95.mean(a, s) = mean(x);
            ci95.half_width(a, s) = 2.093024054408263 * std(x) / sqrt(num_runs);  % t(0.975,19)
        end

        % --- PIR (%)：基于 20 次均值 ---
        mk = mean(data, 2);
        for a = 2:num_algos
            pir(a-1, s) = (mk(a) - mk(1)) / mk(a) * 100;
        end
    end

    %% ---------- console: Nemenyi 汇总 ----------
    fprintf('\n--- Nemenyi Post-Hoc (alpha=%.2f) ---\n', alpha);
    for s = 1:num_sizes
        nem = nemenyi{s};
        fprintf('N=%4d: CD=%.4f | mean ranks: ', params.task_sizes(s), nem.cd);
        fprintf('%s', deal_name_rank(algo_config.names, nem.mean_ranks));
        fprintf('\n         BRKGA vs: ');
        for a = 2:num_algos
            d = nem.mean_ranks(a) - nem.mean_ranks(1);
            if nem.significant(1, a) && d > 0
                mark = '+';      % BRKGA 显著更优
            elseif nem.significant(1, a) && d < 0
                mark = '-';      % BRKGA 显著更差
            else
                mark = '~';      % 无显著差异
            end
            fprintf('%s:%s(p=%.4f) ', algo_config.names{a}, mark, nem.p_matrix(1, a));
        end
        fprintf('\n');
    end

    %% ---------- console: Wilcoxon 汇总 ----------
    fprintf('\n--- Wilcoxon Signed-Rank + Holm (BRKGA vs baselines, H1: BRKGA smaller) ---\n');
    fprintf('Baseline  | ');
    fprintf('N=%-6d ', params.task_sizes);
    fprintf('\n');
    for a = 1:(num_algos-1)
        fprintf('%9s | ', algo_config.names{a+1});
        for s = 1:num_sizes
            if wilcoxon.h_holm(a, s)
                fprintf('*%.2e  ', wilcoxon.p_holm(a, s));
            else
                fprintf(' %.2e  ', wilcoxon.p_holm(a, s));
            end
        end
        fprintf('(* = Holm p < %.2f)\n', alpha);
    end

    %% ---------- console: CI (N=1000) ----------
    [~, s1000] = min(abs(params.task_sizes - 1000));
    fprintf('\n--- 95%% CI at N=%d ---\n', params.task_sizes(s1000));
    for a = 1:num_algos
        fprintf('%9s: %.1f +/- %.1f s\n', algo_config.names{a}, ...
            ci95.mean(a, s1000), ci95.half_width(a, s1000));
    end

    %% ---------- 保存：MAT + CSV ----------
    stat_file = fullfile(outdir, sprintf('stats_tests_%s.mat', func_name));
    save(stat_file, 'friedman', 'nemenyi', 'wilcoxon', 'ci95', 'pir', 'params', 'algo_config');

    save_csvs(friedman, nemenyi, wilcoxon, ci95, pir, params, algo_config, func_name, outdir);

    %% ---------- 保存：LaTeX ----------
    save_latex_friedman(friedman, params, algo_config, func_name, outdir, alpha, scen_tex);
    save_latex_ranks(friedman, params, algo_config, func_name, outdir, scen_tex);
    save_latex_nemenyi(nemenyi, params, algo_config, func_name, outdir, alpha, scen_tex);
    save_latex_wilcoxon(wilcoxon, params, algo_config, func_name, outdir, alpha, scen_tex);
    save_latex_pir(pir, params, algo_config, func_name, outdir, scen_tex);

    %% ---------- 图 ----------
    plot_friedman_ranks(friedman.mean_ranks, params, algo_config, func_name);
    plot_cd_diagram(friedman, nemenyi, params, algo_config, func_name);

    fprintf('\nStatistical outputs saved to: %s\n', outdir);
end

%=======================================================================%
% Friedman 检验（ties 用平均秩；含 ties 校正、Iman-Davenport、Kendall W）%
%=======================================================================%
function [chi2, p_chi2, FF, p_F, R, W] = friedman_test(data)
    [k, Nb] = size(data);          % k 算法 x Nb blocks(runs)
    ranks = zeros(k, Nb);
    for b = 1:Nb
        ranks(:, b) = avg_rank(data(:, b));   % 值越小名次越靠前
    end
    R = mean(ranks, 2);

    chi2 = (12*Nb/(k*(k+1))) * (sum(R.^2) - k*(k+1)^2/4);

    % ties 校正（makespan 为浮点数，一般无并列；有并列时自动生效）
    tie_sum = 0;
    for b = 1:Nb
        [~, ~, ic] = unique(data(:, b));
        cnt = accumarray(ic, 1);
        tie_sum = tie_sum + sum(cnt.^3 - cnt);
    end
    corr = 1 - tie_sum / (Nb * k * (k^2 - 1));
    if corr > 0 && corr < 1
        chi2 = chi2 / corr;
    end

    p_chi2 = gammq_upper((k-1)/2, chi2/2);          % chi2 上尾概率（df=k-1）

    % Iman-Davenport 校正：F_F ~ F(k-1, (k-1)(Nb-1))
    denom = Nb*(k-1) - chi2;
    if denom > eps
        FF = (Nb - 1) * chi2 / denom;
    else
        FF = Inf;                        % 完全一致 (W=1) 的退化情形
    end
    d1 = k - 1;
    d2 = (k - 1) * (Nb - 1);
    if isinf(FF)
        p_F = 0;
    else
        p_F = betainc(d2 ./ (d2 + d1 .* FF), d2/2, d1/2);  % F 上尾概率
    end

    W = chi2 / (Nb * (k - 1));                      % Kendall's W
end

%=======================================================================%
% Nemenyi 事后检验（CD + 逐对 p 值）                                     %
%=======================================================================%
function nem = nemenyi_test(mean_ranks, k, Nb, alpha)
    % Demsar(2006) 表 A2: q_{0.05}（Studentized range / sqrt(2)）
    q_table_005 = [NaN 1.960 2.344 2.569 2.728 2.850 2.949 3.031 3.102 3.164]; % k=2..10
    if k <= 10
        q_alpha = q_table_005(k);
    else
        q_alpha = 2.850;  % 超出范围时退回 k=6 的常用值（请按需扩充表）
    end

    SE = sqrt(k*(k+1) / (6*Nb));
    cd = q_alpha * SE;

    diff = zeros(k); sig = false(k); pmat = ones(k);
    for i = 1:k
        for j = i+1:k
            d = abs(mean_ranks(i) - mean_ranks(j));
            diff(i,j) = d; diff(j,i) = d;
            sig(i,j) = d > cd; sig(j,i) = sig(i,j);
            % Nemenyi p 值：q = z*sqrt(2)，p = 1 - P(Q_{k,inf} <= q)
            z = d / SE;
            pmat(i,j) = max(0, min(1, 1 - srange_cdf(z*sqrt(2), k)));
            pmat(j,i) = pmat(i,j);
        end
    end

    nem = struct('cd', cd, 'q_alpha', q_alpha, 'se', SE, ...
        'mean_ranks', mean_ranks, 'pairwise_diff', diff, ...
        'significant', sig, 'p_matrix', pmat);
end

%=======================================================================%
% Wilcoxon 符号秩（单侧 left: H1 为 median(x-y)<0；ties 校正+连续性校正）%
%=======================================================================%
function [p_left, z, Wplus] = wilcoxon_left(x, y)
    d = x(:) - y(:);
    d(d == 0) = [];
    n = numel(d);
    if n == 0
        p_left = 0.5; z = 0; Wplus = 0; return;
    end
    r = avg_rank(abs(d));
    Wplus = sum(r(d > 0));
    mu = n*(n+1)/4;
    [~, ~, ic] = unique(abs(d));
    cnt = accumarray(ic, 1);
    tie_corr = sum(cnt.^3 - cnt) / 48;
    sigma = sqrt(n*(n+1)*(2*n+1)/24 - tie_corr);
    z = (Wplus - mu + 0.5) / sigma;      % 连续性校正
    p_left = 0.5*erfc(-z/sqrt(2));       % Phi(z)
end

%=======================================================================%
% Holm 校正（含单调性：adj_p(i) = max_{j<=i} min(1,(m-j+1)p_(j))）        %
%=======================================================================%
function adj = holm_adjust(p)
    p = p(:); m = numel(p);
    [ps, idx] = sort(p, 'ascend');
    adj_sorted = cummax((m:-1:1)' .* ps);
    adj_sorted = min(adj_sorted, 1);
    adj = zeros(m, 1);
    adj(idx) = adj_sorted;
end

function y = cummax(x)
    y = x;
    for i = 2:numel(x)
        y(i) = max(y(i-1), x(i));
    end
end

%=======================================================================%
% 并列平均秩（升序：最小值秩为1）                                        %
%=======================================================================%
function r = avg_rank(x)
    x = x(:); n = numel(x);
    [xs, idx] = sort(x, 'ascend');
    r = zeros(n, 1);
    i = 1;
    while i <= n
        j = i;
        while j < n && xs(j+1) == xs(i)
            j = j + 1;
        end
        r(idx(i:j)) = (i + j) / 2;
        i = j + 1;
    end
end

%=======================================================================%
% 卡方上尾概率：Q(df/2, x/2)（级数/连分式，Numerical Recipes）           %
%=======================================================================%
function q = gammq_upper(a, x)
    if x < 0 || a <= 0, q = NaN; return; end
    if x == 0, q = 1; return; end
    if x < a + 1
        q = 1 - gammap_series(a, x);
    else
        q = gammq_cf(a, x);
    end
end

function p = gammap_series(a, x)
    gln = gammaln(a);
    ap = a; term = 1/a; s = term;
    for it = 1:10000
        ap = ap + 1;
        term = term * x / ap;
        s = s + term;
        if abs(term) < abs(s)*1e-14, break; end
    end
    p = s * exp(-x + a*log(x) - gln);
end

function q = gammq_cf(a, x)
    gln = gammaln(a);
    b = x + 1 - a; c = 1/1e-300; d = 1/b; h = d;
    for i = 1:10000
        an = -i*(i - a);
        b = b + 2;
        d = an*d + b;  if abs(d) < 1e-300, d = 1e-300; end
        c = b + an/c;  if abs(c) < 1e-300, c = 1e-300; end
        d = 1/d;
        delta = d*c;
        h = h*delta;
        if abs(delta - 1) < 1e-14, break; end
    end
    q = exp(-x + a*log(x) - gln) * h;
end

%=======================================================================%
% Studentized range 分布 CDF（df=inf，数值积分；用于 Nemenyi p 值）      %
%=======================================================================%
function c = srange_cdf(q, k)
    if q <= 0, c = 0; return; end
    phi = @(x) exp(-0.5*x.^2) / sqrt(2*pi);
    Phi = @(x) 0.5*erfc(-x/sqrt(2));
    f = @(x) k .* phi(x) .* max(Phi(x) - Phi(x - q), 0).^(k-1);
    c = integral(f, -Inf, Inf, 'AbsTol', 1e-12, 'RelTol', 1e-10);
end

function out = ternary(cond, a, b)
    if cond, out = a; else, out = b; end
end

function s = deal_name_rank(names, ranks)
    s = '';
    for a = 1:numel(names)
        s = [s sprintf('%s=%.2f  ', names{a}, ranks(a))]; %#ok<AGROW>
    end
end

%=======================================================================%
% CSV 输出                                                              %
%=======================================================================%
function save_csvs(friedman, nemenyi, wilcoxon, ci95, pir, params, algo_config, func_name, outdir)
    num_sizes = length(params.task_sizes);
    num_algos = algo_config.count;

    % 1. Friedman 汇总（每行一个规模）
    T = table();
    T.tasks = params.task_sizes(:);
    T.chi2_F = friedman.chi2_stats(:);
    T.p_chi2 = friedman.p_values(:);
    T.FF_ImanDavenport = friedman.FF_stats(:);
    T.p_FF = friedman.p_values_F(:);
    T.Kendall_W = friedman.kendall_W(:);
    T.reject_H0 = friedman.reject_null(:);
    for a = 1:num_algos
        T.(sprintf('rank_%s', algo_config.names{a})) = friedman.mean_ranks(a, :)';
    end
    writetable(T, fullfile(outdir, sprintf('friedman_summary_%s.csv', func_name)));

    % 2. Nemenyi 逐对比较（长表）
    rows = {};
    for s = 1:num_sizes
        nem = nemenyi{s};
        for i = 1:num_algos
            for j = i+1:num_algos
                rows(end+1, :) = {params.task_sizes(s), algo_config.names{i}, algo_config.names{j}, ...
                    nem.mean_ranks(i), nem.mean_ranks(j), nem.pairwise_diff(i,j), ...
                    nem.cd, nem.p_matrix(i,j), nem.significant(i,j)}; %#ok<AGROW>
            end
        end
    end
    T = cell2table(rows, 'VariableNames', {'tasks','algo_i','algo_j','rank_i','rank_j', ...
        'rank_diff','CD','nemenyi_p','significant'});
    writetable(T, fullfile(outdir, sprintf('nemenyi_pairwise_%s.csv', func_name)));

    % 3. Wilcoxon 汇总（长表）
    rows = {};
    for s = 1:num_sizes
        for a = 1:(num_algos-1)
            rows(end+1, :) = {params.task_sizes(s), algo_config.names{a+1}, ...
                wilcoxon.p_raw(a,s), wilcoxon.p_holm(a,s), wilcoxon.z_stats(a,s), ...
                wilcoxon.r_effect(a,s), wilcoxon.h_holm(a,s)}; %#ok<AGROW>
        end
    end
    T = cell2table(rows, 'VariableNames', {'tasks','baseline','p_raw','p_holm','z','effect_r','significant'});
    writetable(T, fullfile(outdir, sprintf('wilcoxon_summary_%s.csv', func_name)));

    % 4. 95% CI 汇总
    rows = {};
    for s = 1:num_sizes
        for a = 1:num_algos
            rows(end+1, :) = {params.task_sizes(s), algo_config.names{a}, ...
                ci95.mean(a,s), ci95.half_width(a,s), ...
                ci95.mean(a,s)-ci95.half_width(a,s), ci95.mean(a,s)+ci95.half_width(a,s)}; %#ok<AGROW>
        end
    end
    T = cell2table(rows, 'VariableNames', {'tasks','algorithm','mean','ci_half','ci_lower','ci_upper'});
    writetable(T, fullfile(outdir, sprintf('ci95_summary_%s.csv', func_name)));

    % 5. PIR 汇总
    T = table();
    T.baseline = algo_config.names(2:end)';
    for s = 1:num_sizes
        T.(sprintf('N%d', params.task_sizes(s))) = pir(:, s);
    end
    writetable(T, fullfile(outdir, sprintf('pir_summary_%s.csv', func_name)));
end

%=======================================================================%
% LaTeX: Friedman 表（格式与论文 tab:friedman_fixed 一致）               %
%=======================================================================%
function save_latex_friedman(friedman, params, algo_config, func_name, outdir, alpha, scen_tex)
    f = fopen(fullfile(outdir, sprintf('friedman_test_%s.tex', func_name)), 'w');
    fprintf(f, '\\begin{table}[!htbp]\n\\centering\n\\small\n');
    fprintf(f, '\\caption{Friedman test results for makespan on GoCJ datasets with %s ($H_0$: all algorithms are equivalent; $H_1$: at least one pair differs). Significant $p$-values ($<%.2f$) are highlighted in bold.}\n', scen_tex, alpha);
    fprintf(f, '\\label{tab:friedman_%s}\n', params.scenario);
    fprintf(f, '\\renewcommand{\\arraystretch}{1.15}\n\\setlength{\\tabcolsep}{3pt}\n');
    fprintf(f, '\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}lcccc@{}}\n');
    fprintf(f, '\\toprule\n');
    fprintf(f, 'Tasks & $\\chi^2_F$ & $p$-value & Reject $H_0$ & BRKGA Mean Rank \\\\\n');
    fprintf(f, '\\midrule\n');
    for s = 1:length(params.task_sizes)
        p = friedman.p_values(s);
        if p < 1e-4
            p_str = '$<$0.0001';
        else
            p_str = sprintf('%.4f', p);
        end
        if friedman.reject_null(s)
            p_str = ['\\textbf{' p_str '}'];
        end
        fprintf(f, '%d & %.4f & %s & %s & %.2f \\\\\n', params.task_sizes(s), ...
            friedman.chi2_stats(s), p_str, ternary(friedman.reject_null(s), 'Yes', 'No'), ...
            friedman.mean_ranks(1, s));
    end
    fprintf(f, '\\bottomrule\n\\end{tabular*}\n\\end{table}\n');
    fclose(f);
end

%=======================================================================%
% LaTeX: 全部算法平均秩表（论文正文引用各算法 rank 区间时用）            %
%=======================================================================%
function save_latex_ranks(friedman, params, algo_config, func_name, outdir, scen_tex)
    num_algos = algo_config.count;
    f = fopen(fullfile(outdir, sprintf('mean_ranks_%s.tex', func_name)), 'w');
    fprintf(f, '\\begin{table*}[!htbp]\n\\centering\n\\small\n');
    fprintf(f, '\\caption{Mean Friedman ranks of all algorithms (%s). Lower is better.}\n', scen_tex);
    fprintf(f, '\\label{tab:ranks_%s}\n', params.scenario);
    fprintf(f, '\\begin{tabular}{l');
    for s = 1:length(params.task_sizes), fprintf(f, 'c'); end
    fprintf(f, '}\n\\toprule\nAlgorithm ');
    for s = 1:length(params.task_sizes)
        fprintf(f, '& $N$=%d ', params.task_sizes(s));
    end
    fprintf(f, '\\\\\n\\midrule\n');
    for a = 1:num_algos
        fprintf(f, '%s ', algo_config.names{a});
        for s = 1:length(params.task_sizes)
            fprintf(f, '& %.2f ', friedman.mean_ranks(a, s));
        end
        fprintf(f, '\\\\\n');
    end
    fprintf(f, '\\bottomrule\n\\end{tabular}\n\\end{table*}\n');
    fclose(f);
end

%=======================================================================%
% LaTeX: Nemenyi 表（BRKGA vs 基线，+/−/~ 标记）                        %
%=======================================================================%
function save_latex_nemenyi(nemenyi, params, algo_config, func_name, outdir, alpha, scen_tex)
    num_algos = algo_config.count;
    num_sizes = length(params.task_sizes);
    f = fopen(fullfile(outdir, sprintf('nemenyi_test_%s.tex', func_name)), 'w');
    fprintf(f, '\\begin{table}[!htbp]\n\\centering\n\\small\n');
    fprintf(f, '\\caption{Nemenyi post-hoc test (%s, CD=%.3f at $\\alpha=%.2f$): BRKGA vs. each baseline. ``$+$'': BRKGA significantly better; ``$-$'': significantly worse; ``$\\sim$'': no significant difference.}\n', ...
        scen_tex, nemenyi{1}.cd, alpha);
    fprintf(f, '\\label{tab:nemenyi_%s}\n', params.scenario);
    fprintf(f, '\\setlength{\\tabcolsep}{3pt}\n');
    fprintf(f, '\\begin{tabular}{l');
    for s = 1:num_sizes, fprintf(f, 'c'); end
    fprintf(f, '}\n\\toprule\nBaseline ');
    for s = 1:num_sizes
        fprintf(f, '& %d ', params.task_sizes(s));
    end
    fprintf(f, '\\\\\n\\midrule\n');
    for a = 2:num_algos
        fprintf(f, '%s ', algo_config.names{a});
        for s = 1:num_sizes
            nem = nemenyi{s};
            d = nem.mean_ranks(a) - nem.mean_ranks(1);
            if nem.significant(1, a) && d > 0
                fprintf(f, '& $+$ ');
            elseif nem.significant(1, a) && d < 0
                fprintf(f, '& $-$ ');
            else
                fprintf(f, '& $\\sim$ ');
            end
        end
        fprintf(f, '\\\\\n');
    end
    fprintf(f, '\\bottomrule\n\\end{tabular}\n\\end{table}\n');
    fclose(f);

    % 附：Nemenyi p 值表（BRKGA vs 基线）
    f = fopen(fullfile(outdir, sprintf('nemenyi_pvalues_%s.tex', func_name)), 'w');
    fprintf(f, '\\begin{table}[!htbp]\n\\centering\n\\small\n');
    fprintf(f, '\\caption{Nemenyi post-hoc $p$-values: BRKGA vs. each baseline (%s). Significant values ($<%.2f$) in bold.}\n', scen_tex, alpha);
    fprintf(f, '\\label{tab:nemenyi_p_%s}\n', params.scenario);
    fprintf(f, '\\setlength{\\tabcolsep}{3pt}\n');
    fprintf(f, '\\begin{tabular}{l');
    for s = 1:num_sizes, fprintf(f, 'c'); end
    fprintf(f, '}\n\\toprule\nBaseline ');
    for s = 1:num_sizes
        fprintf(f, '& %d ', params.task_sizes(s));
    end
    fprintf(f, '\\\\\n\\midrule\n');
    for a = 2:num_algos
        fprintf(f, '%s ', algo_config.names{a});
        for s = 1:num_sizes
            p = nemenyi{s}.p_matrix(1, a);
            if p < 1e-4, p_str = '$<$0.0001'; else, p_str = sprintf('%.4f', p); end
            if p < alpha
                fprintf(f, '& \\textbf{%s} ', p_str);
            else
                fprintf(f, '& %s ', p_str);
            end
        end
        fprintf(f, '\\\\\n');
    end
    fprintf(f, '\\bottomrule\n\\end{tabular}\n\\end{table}\n');
    fclose(f);
end

%=======================================================================%
% LaTeX: Wilcoxon 表（Holm 校正 p 值 + 效应量 r）                       %
%=======================================================================%
function save_latex_wilcoxon(wilcoxon, params, algo_config, func_name, outdir, alpha, scen_tex)
    num_algos = algo_config.count;
    num_sizes = length(params.task_sizes);
    f = fopen(fullfile(outdir, sprintf('wilcoxon_test_%s.tex', func_name)), 'w');
    fprintf(f, '\\begin{table*}[!htbp]\n\\centering\n\\small\n');
    fprintf(f, '\\caption{Wilcoxon signed-rank test with Holm correction: BRKGA vs. each baseline (%s, lower makespan is better). Holm-adjusted $p$-values with effect size $r$ in parentheses; significant entries ($p<%.2f$) in bold.}\n', scen_tex, alpha);
    fprintf(f, '\\label{tab:wilcoxon_%s}\n', params.scenario);
    fprintf(f, '\\setlength{\\tabcolsep}{3pt}\n');
    fprintf(f, '\\begin{tabular}{l');
    for s = 1:num_sizes, fprintf(f, 'c'); end
    fprintf(f, '}\n\\toprule\nBaseline ');
    for s = 1:num_sizes
        fprintf(f, '& $N$=%d ', params.task_sizes(s));
    end
    fprintf(f, '\\\\\n\\midrule\n');
    for a = 1:(num_algos-1)
        fprintf(f, '%s ', algo_config.names{a+1});
        for s = 1:num_sizes
            p = wilcoxon.p_holm(a, s);
            r = wilcoxon.r_effect(a, s);
            if p < 1e-4, p_str = '$<$0.0001'; else, p_str = sprintf('%.4f', p); end
            if wilcoxon.h_holm(a, s)
                fprintf(f, '& \\textbf{%s} (%.2f) ', p_str, r);
            else
                fprintf(f, '& %s (%.2f) ', p_str, r);
            end
        end
        fprintf(f, '\\\\\n');
    end
    fprintf(f, '\\bottomrule\n\\end{tabular}\n\\end{table*}\n');
    fclose(f);
end

%=======================================================================%
% LaTeX: PIR 表                                                         %
%=======================================================================%
function save_latex_pir(pir, params, algo_config, func_name, outdir, scen_tex)
    num_sizes = length(params.task_sizes);
    f = fopen(fullfile(outdir, sprintf('pir_%s.tex', func_name)), 'w');
    fprintf(f, '\\begin{table*}[!htbp]\n\\centering\n\\small\n');
    fprintf(f, '\\caption{Performance Improvement Ratio (PIR, %%) of BRKGA over each baseline (%s).}\n', scen_tex);
    fprintf(f, '\\label{tab:pir_%s}\n', params.scenario);
    fprintf(f, '\\setlength{\\tabcolsep}{3pt}\n');
    fprintf(f, '\\begin{tabular}{l');
    for s = 1:num_sizes, fprintf(f, 'c'); end
    fprintf(f, '}\n\\toprule\nBaseline ');
    for s = 1:num_sizes
        fprintf(f, '& $N$=%d ', params.task_sizes(s));
    end
    fprintf(f, '\\\\\n\\midrule\n');
    for a = 1:size(pir, 1)
        fprintf(f, '%s ', algo_config.names{a+1});
        for s = 1:num_sizes
            fprintf(f, '& %.2f ', pir(a, s));
        end
        fprintf(f, '\\\\\n');
    end
    fprintf(f, '\\bottomrule\n\\end{tabular}\n\\end{table*}\n');
    fclose(f);
end

%=======================================================================%
% 图：Friedman 平均排名曲线                                              %
%=======================================================================%
function plot_friedman_ranks(mean_ranks, params, algo_config, func_name)
    T = params.task_sizes;
    num_algos = algo_config.count;

    fig = figure('Units','inches','Position',[1 1 3.5 2.5],'Color','w', 'Visible','off');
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

    print(fig, '-depsc', fullfile(params.output_path, sprintf('friedman_ranks_%s.eps', func_name)));
    print(fig, '-dpng', '-r300', fullfile(params.output_path, sprintf('friedman_ranks_%s.png', func_name)));
    close(fig);
end

%=======================================================================%
% 图：Nemenyi Critical Difference (CD) 图（标准画法：轴线+不显著连条）   %
%=======================================================================%
function plot_cd_diagram(friedman, nemenyi, params, algo_config, func_name)
    % 选 N=1000（没有则取最后一个规模）
    s_idx = find(params.task_sizes == 1000, 1);
    if isempty(s_idx), s_idx = length(params.task_sizes); end

    mean_ranks = nemenyi{s_idx}.mean_ranks;
    cd = nemenyi{s_idx}.cd;
    k = algo_config.count;

    [sorted_ranks, order] = sort(mean_ranks, 'ascend');
    sorted_names = algo_config.names(order);

    fig = figure('Units','inches','Position',[1 1 5.5 2.6],'Color','w', 'Visible','off');
    hold on;

    y0 = 0;                          % 轴线高度
    xlim_lo = max(0.5, min(sorted_ranks) - 0.6);
    xlim_hi = max(sorted_ranks) + 0.6;

    % 主轴线 + 刻度
    plot([xlim_lo, xlim_hi], [y0, y0], 'k-', 'LineWidth', 1);
    ticks = floor(xlim_lo):ceil(xlim_hi);
    for t = ticks
        plot([t, t], [y0, y0+0.06], 'k-', 'LineWidth', 1);
        text(t, y0+0.12, num2str(t), 'HorizontalAlignment','center', 'FontSize', 8);
    end
    text(mean([xlim_lo xlim_hi]), y0+0.35, 'Average Rank', ...
        'HorizontalAlignment','center', 'FontSize', 9);

    % 算法标记：前一半引到轴上方左侧，后一半右侧（交替避免重叠）
    for i = 1:k
        r = sorted_ranks(i);
        c = algo_config.colors{order(i)};
        if i <= ceil(k/2)
            xt = xlim_lo; ha = 'left';  yy = -0.25*i;
            plot([xt, r], [yy, y0], '-', 'Color', c);
            text(xt-0.05, yy, sorted_names{i}, 'HorizontalAlignment','right', ...
                'FontSize', 8, 'Interpreter','none', 'Color', c);
        else
            xt = xlim_hi; ha = 'right'; yy = -0.25*(k-i+1);
            plot([r, xt], [y0, yy], '-', 'Color', c);
            text(xt+0.05, yy, sorted_names{i}, 'HorizontalAlignment','left', ...
                'FontSize', 8, 'Interpreter','none', 'Color', c);
        end
        plot(r, y0, 'o', 'Color', c, 'MarkerFaceColor', c, 'MarkerSize', 6);
    end

    % 不显著连条：对每个排序位置 i，找满足 r_j - r_i <= CD 的最远 j
    level = 0;
    drawn = zeros(0, 2);
    for i = 1:k-1
        j = i;
        while j+1 <= k && (sorted_ranks(j+1) - sorted_ranks(i)) <= cd
            j = j + 1;
        end
        if j > i
            seg = [sorted_ranks(i), sorted_ranks(j)];
            % 避免与已画的完全相同
            dup = any(drawn(:,1) == seg(1) & drawn(:,2) == seg(2));
            if ~dup
                level = level + 1;
                yy = y0 + 0.35 + 0.12*level;
                plot(seg, [yy, yy], 'k-', 'LineWidth', 2.5);
                drawn(end+1, :) = seg; %#ok<AGROW>
            end
        end
    end

    % CD 标尺
    cd_y = y0 + 0.35 + 0.12*(level+1);
    plot([xlim_lo, xlim_lo+cd], [cd_y, cd_y], 'r-', 'LineWidth', 1.5);
    text(xlim_lo+cd/2, cd_y+0.10, sprintf('CD = %.3f', cd), ...
        'HorizontalAlignment','center', 'FontSize', 8, 'Color', 'r');

    title(sprintf('Nemenyi CD diagram (N=%d)', params.task_sizes(s_idx)), 'FontSize', 9);
    xlim([xlim_lo-1.2, xlim_hi+1.2]);
    ylim([-0.25*ceil(k/2)-0.3, cd_y+0.35]);
    axis off;

    print(fig, '-depsc', fullfile(params.output_path, sprintf('cd_diagram_%s.eps', func_name)));
    print(fig, '-dpng', '-r300', fullfile(params.output_path, sprintf('cd_diagram_%s.png', func_name)));
    close(fig);
end
