%___________________________________________________________________%
% BRKGA_cfg.m —— 参数可配置版 BRKGA（仅用于消融/敏感性分析）           %
%-------------------------------------------------------------------%
% 与 BRKGA.m 完全同构，唯一区别：elite/mutant/bias 由 cfg 传入，       %
% 以便在同一套种子下做单因子扫描与组件消融。                          %
% 注意：elitenum/mutantnum 采用 max(1,...) 下限，与 BRKGA.m 一致；     %
%       p_e = 0 时因此退化为“单精英”（1 个精英个体），而非真正零精英。 %
%___________________________________________________________________%
function [Score, Position, Convergence_curve] = BRKGA_cfg(SearchAgents_no, Max_iter, lb, ub, dim, fobj, tasks, vm_powers, cfg)

    elite_ratio  = cfg.elite_ratio;
    mutant_ratio = cfg.mutant_ratio;
    bias         = cfg.bias;

    elitenum  = max(1, floor(elite_ratio * SearchAgents_no));
    mutantnum = max(1, floor(mutant_ratio * SearchAgents_no));
    crossnum  = SearchAgents_no - elitenum - mutantnum;

    if isscalar(lb)
        VarMin = lb * ones(1, dim);
        VarMax = ub * ones(1, dim);
    else
        VarMin = lb(:)';
        VarMax = ub(:)';
    end

    X = rand(SearchAgents_no, dim) .* (VarMax - VarMin) + VarMin;
    fitness = zeros(1, SearchAgents_no);
    for i = 1:SearchAgents_no
        fitness(i) = fobj(X(i,:), tasks, vm_powers);
    end

    Score = min(fitness);
    [~, bestIdx] = min(fitness);
    Position = X(bestIdx, :);

    Convergence_curve = zeros(1, Max_iter);
    Convergence_curve(1) = Score;

    for it = 2:Max_iter
        [fitness_sorted, sortIdx] = sort(fitness);
        X_sorted = X(sortIdx, :);

        elite_X    = X_sorted(1:elitenum, :);
        elite_fit  = fitness_sorted(1:elitenum);
        nonelite_X = X_sorted(elitenum+1:end, :);

        new_X   = zeros(SearchAgents_no, dim);
        new_fit = zeros(1, SearchAgents_no);

        new_X(1:elitenum, :) = elite_X;
        new_fit(1:elitenum)  = elite_fit;

        for j = 1:mutantnum
            idx = elitenum + j;
            new_X(idx, :) = rand(1, dim) .* (VarMax - VarMin) + VarMin;
            new_fit(idx)  = fobj(new_X(idx, :), tasks, vm_powers);
        end

        for j = 1:crossnum
            idx = elitenum + mutantnum + j;
            p1 = elite_X(randi(elitenum), :);
            p2 = nonelite_X(randi(size(nonelite_X,1)), :);

            child = zeros(1, dim);
            for k = 1:dim
                if rand < bias
                    child(k) = p1(k);
                else
                    child(k) = p2(k);
                end
            end
            new_X(idx, :) = child;
            new_fit(idx)  = fobj(child, tasks, vm_powers);
        end

        X       = new_X;
        fitness = new_fit;

        [min_fit, min_idx] = min(fitness);
        if min_fit < Score
            Score    = min_fit;
            Position = X(min_idx, :);
        end

        Convergence_curve(it) = Score;
    end
end
