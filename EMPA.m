%___________________________________________________________________%
% EMPA (Enhanced Marine Predator Algorithm) source codes version 1.0 %
% 接口完全对齐 BRKGA 版本                                            %
% 输入：SearchAgents_no, Max_iter, lb, ub, dim, fobj, tasks, vm_powers %
% 输出：[Score, Position, Convergence_curve]                         %
%___________________________________________________________________%

function [Score, Position, Convergence_curve] = EMPA(SearchAgents_no, Max_iter, lb, ub, dim, fobj, tasks, vm_powers)
    % ====================== EMPA 核心参数（论文固定）======================
    FADs = 0.2;          
    P_const = 0.5;       
    wmax = 0.5;          
    wmin = 0.05;         
    a = 3;               
    golden = (sqrt(5)-1)/2; 

    % 边界统一处理（和BRKGA完全一致）
    if isscalar(lb)
        VarMin = lb * ones(1, dim);
        VarMax = ub * ones(1, dim);
    else
        VarMin = lb(:)';
        VarMax = ub(:)';
    end

    % ====================== 初始化种群（和BRKGA完全一致）======================
    X = rand(SearchAgents_no, dim) .* (VarMax - VarMin) + VarMin;
    fitness = zeros(1, SearchAgents_no);
    for i = 1:SearchAgents_no
        fitness(i) = fobj(X(i,:), tasks, vm_powers);
    end

    % 初始最优
    Score = min(fitness);
    [~, bestIdx] = min(fitness);
    Position = X(bestIdx, :);

    % ====================== 收敛曲线 ======================
    Convergence_curve = zeros(1, Max_iter);
    Convergence_curve(1) = Score;

    % ====================== 主迭代循环 ======================
    for it = 2:Max_iter
        % 计算精英个体
        [~, idx_best] = min(fitness);
        elite = X(idx_best, :);  
        elite_pop = repmat(elite, SearchAgents_no, 1);

        CF = (1 - it/Max_iter) ^ (2*it/Max_iter);
        w  = wmin + (wmax-wmin) * exp( -(a*it/Max_iter)^2 );   % ← 这里已修正 MaxIter → Max_iter

        % ==================== EMPA 位置更新 ====================
        for i = 1:SearchAgents_no
            if it < Max_iter/3
                % 阶段 1：勘探 + WOA 混合
                RB = randn(1,dim);
                step = RB .* (elite_pop(i,:) - RB.*X(i,:));
                prey_mpa = X(i,:) + P_const * rand(1,dim) .* step;
                prey_woa = WOA_operator(elite_pop(i,:), X(i,:), it, Max_iter, dim);

                f1 = fobj(prey_mpa, tasks, vm_powers);
                f2 = fobj(prey_woa, tasks, vm_powers);
                
                % ← 关键修复：三元运算符改为 if-else
                if f1 < f2
                    X(i,:) = prey_mpa;
                else
                    X(i,:) = prey_woa;
                end

            elseif it <= 2*Max_iter/3
                % 阶段 2：过渡 + 非线性权重
                if i <= SearchAgents_no/2
                    RL = Levy(1,dim);
                    step = RL .* (elite_pop(i,:) - RL.*X(i,:));
                    X(i,:) = w * X(i,:) + P_const * rand(1,dim) .* step;
                else
                    RB = randn(1,dim);
                    step = RB .* (RB.*elite_pop(i,:) - X(i,:));
                    X(i,:) = w * elite_pop(i,:) + P_const * CF * step;
                end
            else
                % 阶段 3：开发
                RL = Levy(1,dim);
                step = RL .* (RL.*elite_pop(i,:) - X(i,:));
                X(i,:) = elite_pop(i,:) + P_const * CF * step;
            end
        end

        % 边界修剪（和BRKGA一致）
        for i = 1:SearchAgents_no
            X(i,:) = max(X(i,:), VarMin);
            X(i,:) = min(X(i,:), VarMax);
        end

        % FADs 策略
        X = Apply_FADs(X, SearchAgents_no, dim, FADs, VarMin, VarMax);

        % 黄金正弦优化
        X = Golden_Sine(X, elite, SearchAgents_no, dim, golden, VarMin, VarMax);

        % 重新计算适应度
        for i = 1:SearchAgents_no
            fitness(i) = fobj(X(i,:), tasks, vm_powers);
        end

        % ==================== 更新最优（和BRKGA完全一致）====================
        [min_fit, min_idx] = min(fitness);
        if min_fit < Score
            Score = min_fit;
            Position = X(min_idx, :);
        end

        Convergence_curve(it) = Score;
    end
end

% ====================== 内部工具函数（保持不变）======================
function pos = WOA_operator(elite, prey, iter, max_iter, dim)
    a = 2 - iter*(2/max_iter);
    A = 2*a*rand - a;
    C = 2*rand;
    if rand < 0.5
        if abs(A) < 1
            D = abs(C*elite - prey);
            pos = elite - A*D;
        else
            pos = rand(1,dim) - A*abs(C*rand(1,dim)-prey);
        end
    else
        pos = abs(elite-prey) .* exp(1*(rand*2-1)) .* cos(2*pi*(rand*2-1)) + elite;
    end
end

function y = Levy(d, n)
    beta = 1.5;
    sigma = (gamma(1+beta)*sin(pi*beta/2)/(gamma((1+beta)/2)*beta*2^((beta-1)/2)))^(1/beta);
    u = randn(d,n)*sigma;
    v = randn(d,n);
    y = u ./ abs(v).^(1/beta);
end

function X = Apply_FADs(X, pop_size, dim, FADs, lb, ub)
    for i = 1:pop_size
        if rand < FADs
            X(i,:) = X(i,:) + (lb + rand(1,dim).*(ub-lb)) .* (randi([0,1],1,dim));
        else
            r1 = randi(pop_size);
            r2 = randi(pop_size);
            X(i,:) = X(i,:) + FADs*(2-rand) .* (X(r1,:)-X(r2,:));
        end
    end
end

function X = Golden_Sine(X, best, pop_size, dim, golden, lb, ub)
    for i = 1:pop_size
        R1 = rand*2*pi;
        R2 = rand*pi;
        c1 = pi + (1-golden)*2*pi;
        c2 = pi + golden*2*pi;
        X(i,:) = X(i,:).*abs(sin(R1)) - R2*sin(R1).*abs(c1*best - c2*X(i,:));
        X(i,:) = max(X(i,:), lb);
        X(i,:) = min(X(i,:), ub);
    end
end