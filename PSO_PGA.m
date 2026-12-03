%___________________________________________________________________%
% PSO_PGA: Phagocytosis-based PSO-GA Hybrid Algorithm for Cloud Task Scheduling
% 论文：Task scheduling of cloud computing based on hybrid particle swarm algorithm and genetic algorithm
% 接口完全对齐 BRKGA 版本
% 输入：SearchAgents_no, Max_iter, lb, ub, dim, fobj, tasks, vm_powers
% 输出：[Score, Position, Convergence_curve]
%___________________________________________________________________%

function [Score, Position, Convergence_curve] = PSO_PGA(SearchAgents_no, Max_iter, lb, ub, dim, fobj, tasks, vm_powers)
    % ====================== 算法参数（论文标准）======================
    crossover_prob = 1.0;       % 交叉概率
    mutation_prob = 0.05;       % 变异概率
    num_split = 10;             % 片段分割数

    % 边界处理（和BRKGA完全一致）
    if isscalar(lb)
        VarMin = lb * ones(1, dim);
        VarMax = ub * ones(1, dim);
    else
        VarMin = lb(:)';
        VarMax = ub(:)';
    end

    num_vm = VarMax(1);         % 虚拟机数量

    % ====================== 初始化种群 ======================
    X = rand(SearchAgents_no, dim) .* (VarMax - VarMin) + VarMin;
    fitness = zeros(1, SearchAgents_no);

    % 初始适应度
    for i = 1:SearchAgents_no
        fitness(i) = fobj(X(i,:), tasks, vm_powers);
    end

    % 初始化最优
    Score = min(fitness);
    [~, bestIdx] = min(fitness);
    Position = X(bestIdx, :);

    % 收敛曲线
    Convergence_curve = zeros(1, Max_iter);
    Convergence_curve(1) = Score;

    % ====================== 主迭代 ======================
    for it = 2:Max_iter
        % ====================== 核心步骤1：种群划分（吞噬/普通/病菌）======================
        [phagocyte, normal, pathogen, X, fitness] = ...
            split_population(X, fitness, SearchAgents_no, dim, num_vm, tasks, vm_powers);

        % ====================== 核心步骤2：吞噬机制操作 ======================
        new_phago = phagocytosis_operation(phagocyte, pathogen, num_split, dim);

        % ====================== 核心步骤3：交叉操作（普通种群）======================
        new_normal = crossover_operation(normal, crossover_prob, dim);

        % ====================== 核心步骤4：合并种群 ======================
        X = merge_populations(new_phago, new_normal, pathogen, SearchAgents_no, dim);

        % ====================== 核心步骤5：变异操作 ======================
        X = mutation_operation(X, mutation_prob, dim, VarMin, VarMax);

        % ====================== 核心步骤6：反馈机制（PSO经验）=====================
        X = feedback_mechanism(X, Position, SearchAgents_no, dim);

        % 边界裁剪
        X = max(X, VarMin);
        X = min(X, VarMax);

        % 重新计算适应度
        for i = 1:SearchAgents_no
            fitness(i) = fobj(X(i,:), tasks, vm_powers);
        end

        % 更新全局最优（同BRKGA）
        [min_fit, min_idx] = min(fitness);
        if min_fit < Score
            Score = min_fit;
            Position = X(min_idx, :);
        end

        Convergence_curve(it) = Score;
    end
end

%==========================================================================
% 函数1：种群划分（两次划分：适应度 + 负载均衡标准差）→ 论文 2.4.4
%==========================================================================
function [phago, normal, patho, X, fitness] = split_population(X, fitness, pop_num, dim, num_vm, tasks, vm_mips)
    fit_mean = mean(fitness);
    phago_idx = []; patho_idx = [];

    % 第一次划分：按适应度
    for i = 1:pop_num
        if fitness(i) > fit_mean
            phago_idx = [phago_idx, i];
        else
            patho_idx = [patho_idx, i];
        end
    end

    phago = X(phago_idx, :);
    patho = X(patho_idx, :);

    % 第二次划分：按负载均衡标准差
    phago = split_by_load_balance(phago, num_vm, tasks, vm_mips);
    patho = split_by_load_balance(patho, num_vm, tasks, vm_mips);

    normal = [];
    [phago, normal1] = split_sub(phago);
    [patho, normal2] = split_sub(patho);

    normal = [normal1; normal2];

    if isempty(phago), phago = X(1:min(5,pop_num),:); end
    if isempty(patho), patho = X(1:min(5,pop_num),:); end
    if isempty(normal), normal = X(1:min(5,pop_num),:); end
end

%==========================================================================
% 函数2：吞噬机制（高适应度片段吞噬低适应度片段）→ 论文 2.4.5
%==========================================================================
function new_phago = phagocytosis_operation(phago, patho, num_split, dim)
    new_phago = phago;
    len_p = min(size(phago,1), size(patho,1));
    if len_p == 0, return; end

    seg_len = max(1, floor(dim / num_split));

    for i = 1:len_p
        p = phago(i,:);
        q = patho(i,:);

        for s = 1:num_split
            st = (s-1)*seg_len + 1;
            ed = min(s*seg_len, dim);
            if st > dim, break; end

            fit_p = mean(p(st:ed));
            fit_q = mean(q(st:ed));

            if fit_p > fit_q
                q(st:ed) = p(st:ed);
            else
                p(st:ed) = q(st:ed);
            end
        end
        new_phago(i,:) = p;
    end
end

%==========================================================================
% 函数3：两点交叉 → 论文 2.4.6
%==========================================================================
function new_normal = crossover_operation(normal, cp, dim)
    new_normal = normal;
    n = size(normal,1);
    if n < 2, return; end

    for i = 1:2:n-1
        if rand < cp
            p1 = normal(i,:);
            p2 = normal(i+1,:);
            c1 = randi(dim);
            c2 = randi(dim);
            if c1 > c2, t=c1;c1=c2;c2=t;end

            child = p1;
            child(c1:c2) = p2(c1:c2);
            new_normal(i,:) = child;
        end
    end
end

%==========================================================================
% 函数4：变异 → 论文 2.4.8
%==========================================================================
function X = mutation_operation(X, mp, dim, lb, ub)
    n = size(X,1);
    for i = 1:n
        for j = 1:dim
            if rand < mp
                X(i,j) = lb(j) + rand()*(ub(j)-lb(j));
            end
        end
    end
end

%==========================================================================
% 函数5：反馈机制（pbest + gbest）→ 论文 2.4.3
%==========================================================================
function X = feedback_mechanism(X, gbest, pop_num, dim)
    for i = 1:pop_num
        p = X(i,:);
        % 随机学习自身经验 & 全局经验
        p_num = randi(dim);
        for j = 1:p_num
            pos = randi(dim);
            p(pos) = gbest(pos);
        end
        X(i,:) = p;
    end
end

%==========================================================================
% 函数6：种群合并 → 论文 2.4.7
%==========================================================================
function X = merge_populations(phago, normal, patho, pop_num, dim)
    pool = [phago; normal; patho];
    n_pool = size(pool,1);
    X = zeros(pop_num, dim);

    for i = 1:pop_num
        if i <= size(phago,1)
            X(i,:) = phago(i,:);
        elseif i <= size(phago,1)+size(normal,1)
            X(i,:) = normal(i-size(phago,1),:);
        else
            X(i,:) = patho(randi(size(patho,1)),:);
        end
    end
end

%==========================================================================
% 工具：负载均衡标准差计算
%==========================================================================
function pop = split_by_load_balance(pop, num_vm, tasks, vm_mips)
    if isempty(pop), return; end
    n = size(pop,1);
    bl = zeros(1,n);
    for i = 1:n
        s = floor(pop(i,:)) + 1;
        s(s<1)=1; s(s>num_vm)=num_vm;
        time = zeros(1,num_vm);
        for j = 1:length(s)
            time(s(j)) = time(s(j)) + tasks(j)/vm_mips(s(j));
        end
        avg = mean(time);
        bl(i) = sqrt(sum((time-avg).^2)/num_vm);
    end
    [~,idx] = sort(bl);
    pop = pop(idx(1:floor(end/2)),:);
end

%==========================================================================
% 工具：子群划分
%==========================================================================
function [keep, normal] = split_sub(pop)
    keep = []; normal = [];
    n = size(pop,1);
    if n < 2
        keep = pop; normal = [];
        return;
    end
    mid = floor(n/2);
    keep = pop(1:mid,:);
    normal = pop(mid+1:end,:);
end