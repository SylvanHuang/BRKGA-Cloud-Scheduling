%___________________________________________________________________%
% BRKGA (Biased Random-Key Genetic Algorithm) source codes version 2.0 %
% 通用版 - 无全局变量，编解码在fobj.m中处理，仅输出连续值向量        %
% 输入新增：tasks, vm_powers（传递给fobj）                            %
% 输出参数：[Score, Position, Convergence_curve]（保持不变）         %
%___________________________________________________________________%

function [Score, Position, Convergence_curve] = BRKGA(SearchAgents_no, Max_iter, lb, ub, dim, fobj, tasks, vm_powers)
    % ====================== BRKGA 参数 ======================
    elite_ratio = 0.10;   % Elite 比例
    mutant_ratio = 0.15;  % Mutant 比例
    bias = 0.70;          % 偏置交叉概率
    
    elitenum  = max(1, floor(elite_ratio * SearchAgents_no));
    mutantnum = max(1, floor(mutant_ratio * SearchAgents_no));
    crossnum  = SearchAgents_no - elitenum - mutantnum;
    
    % 边界统一处理
    if isscalar(lb)
        VarMin = lb * ones(1, dim);
        VarMax = ub * ones(1, dim);
    else
        VarMin = lb(:)';
        VarMax = ub(:)';
    end
    
    % ====================== 初始化种群（仅生成连续值）======================
    X = rand(SearchAgents_no, dim) .* (VarMax - VarMin) + VarMin;
    fitness = zeros(1, SearchAgents_no);
    % 计算适应度：调用fobj，传递tasks/vm_powers（无全局变量）
    for i = 1:SearchAgents_no
        fitness(i) = fobj(X(i,:), tasks, vm_powers);
    end
    
    % 初始最优
    Score = min(fitness);
    [~, bestIdx] = min(fitness);
    Position = X(bestIdx, :);
    
    % ====================== 记录收敛曲线 ======================
    Convergence_curve = zeros(1, Max_iter);
    Convergence_curve(1) = Score;
    
    % ====================== 主迭代循环 ======================
    for it = 2:Max_iter
        % 按适应度排序
        [fitness_sorted, sortIdx] = sort(fitness);
        X_sorted = X(sortIdx, :);
        
        % 分离 Elite 和 Non-Elite
        elite_X    = X_sorted(1:elitenum, :);
        elite_fit  = fitness_sorted(1:elitenum);
        nonelite_X = X_sorted(elitenum+1:end, :);
        
        % ==================== 生成新一代种群 ====================
        new_X   = zeros(SearchAgents_no, dim);
        new_fit = zeros(1, SearchAgents_no);
        
        % 1. 直接保留全部 Elite
        new_X(1:elitenum, :)   = elite_X;
        new_fit(1:elitenum)    = elite_fit;
        
        % 2. 生成 Mutant（仅连续值）
        for j = 1:mutantnum
            idx = elitenum + j;
            new_X(idx, :) = rand(1, dim) .* (VarMax - VarMin) + VarMin;
            new_fit(idx)  = fobj(new_X(idx, :), tasks, vm_powers);
        end
        
        % 3. 生成 Biased Crossover 个体（仅连续值）
        for j = 1:crossnum
            idx = elitenum + mutantnum + j;
            % 随机选择父代
            p1 = elite_X(randi(elitenum), :);
            p2 = nonelite_X(randi(size(nonelite_X,1)), :);
            
            child = zeros(1, dim);
            for k = 1:dim
                if rand < bias
                    child(k) = p1(k);   % 偏向 Elite（连续值）
                else
                    child(k) = p2(k);
                end
            end
            new_X(idx, :) = child;
            new_fit(idx)  = fobj(child, tasks, vm_powers);
        end
        
        % 更新当前种群
        X       = new_X;
        fitness = new_fit;
        
        % 更新全局最优
        [min_fit, min_idx] = min(fitness);
        if min_fit < Score
            Score    = min_fit;
            Position = X(min_idx, :);
        end
        
        % 保存收敛曲线
        Convergence_curve(it) = Score;
    end
end