%___________________________________________________________________%
% GBO: Gradient-Based Optimizer (2020)
% Paper: Gradient-Based Optimizer: A New Metaheuristic Optimization Algorithm
% 接口完全匹配 BRKGA —— 无 round，无取整，纯连续解
% 输入：SearchAgents_no, Max_iter, lb, ub, dim, fobj, tasks, vm_powers
% 输出：Best_score, Best_pos, Convergence_curve
%___________________________________________________________________%

function [Best_score, Best_pos, Convergence_curve] = GBO(SearchAgents_no, Max_iter, lb, ub, dim, fobj, tasks, vm_powers)

    % ========== 边界处理（与BRKGA完全一致）==========
    if isscalar(lb)
        lb = lb * ones(1, dim);
        ub = ub * ones(1, dim);
    end

    % ========== GBO 原始参数 ==========
    pr = 0.5;
    nV = dim;

    % ========== 初始化种群 ==========
    X = initialization(SearchAgents_no, nV, ub, lb);
    Cost = zeros(SearchAgents_no, 1);

    % 计算适应度（无 round，和 BRKGA 一致）
    for i = 1:SearchAgents_no
        Cost(i) = fobj(X(i,:), tasks, vm_powers);
    end

    % 排序取最优/最差
    [~, Ind] = sort(Cost);
    Best_score = Cost(Ind(1));
    Best_pos = X(Ind(1), :);
    Worst_Cost = Cost(Ind(end));
    Worst_pos = X(Ind(end), :);

    Convergence_curve = zeros(1, Max_iter);

    %% ========== 主迭代循环 ==========
    for it = 1:Max_iter
        beta = 0.2 + (1.2 - 0.2) * (1 - (it/Max_iter)^3)^2;
        alpha = abs(beta .* sin((3*pi/2 + sin(3*pi/2*beta))));

        for i = 1:SearchAgents_no
            A1 = fix(rand(1, SearchAgents_no)*SearchAgents_no) + 1;
            r1 = A1(1); r2 = A1(2);
            r3 = A1(3); r4 = A1(4);

            Xm = (X(r1,:)+X(r2,:)+X(r3,:)+X(r4,:)) / 4;
            ro  = alpha .* (2*rand - 1);
            ro1 = alpha .* (2*rand - 1);
            eps = 5e-3 * rand;

            % 第一步更新
            DM = rand .* ro .* (Best_pos - X(r1,:)); Flag = 1;
            GSR = GradientSearchRule(ro1, Best_pos, Worst_pos, X(i,:), X(r1,:), DM, eps, Xm, Flag);
            DM = rand .* ro .* (Best_pos - X(r1,:));
            X1 = X(i,:) - GSR + DM;

            % 第二步更新
            DM = rand .* ro .* (X(r1,:)-X(r2,:)); Flag = 2;
            GSR = GradientSearchRule(ro1, Best_pos, Worst_pos, X(i,:), X(r1,:), DM, eps, Xm, Flag);
            DM = rand .* ro .* (X(r1,:)-X(r2,:));
            X2 = Best_pos - GSR + DM;

            % 组合更新
            Xnew = zeros(1, nV);
            for j = 1:nV
                ro = alpha .* (2*rand - 1);
                X3 = X(i,j) - ro .* (X2(j) - X1(j));
                ra = rand; rb = rand;
                Xnew(j) = ra.*(rb.*X1(j)+(1-rb).*X2(j)) + (1-ra).*X3;
            end

            % Local escaping operator (LEO)
            if rand < pr
                k = fix(rand*SearchAgents_no) + 1;
                f1 = -1 + (1-(-1)).*rand();
                f2 = -1 + (1-(-1)).*rand();
                ro = alpha .* (2*rand - 1);
                Xk = unifrnd(lb, ub, 1, nV);

                L1 = rand < 0.5;
                u1 = L1.*2*rand + (1-L1).*1;
                u2 = L1.*rand + (1-L1).*1;
                u3 = L1.*rand + (1-L1).*1;
                L2 = rand < 0.5;
                Xp = (1-L2).*X(k,:) + (L2).*Xk;

                if u1 < 0.5
                    Xnew = Xnew + f1.*(u1.*Best_pos-u2.*Xp) + f2.*ro.*(u3.*(X2-X1)+u2.*(X(r1,:)-X(r2,:)))/2;
                else
                    Xnew = Best_pos + f1.*(u1.*Best_pos-u2.*Xp) + f2.*ro.*(u3.*(X2-X1)+u2.*(X(r1,:)-X(r2,:)))/2;
                end
            end

            % 边界处理
            Flag4ub = Xnew > ub;
            Flag4lb = Xnew < lb;
            Xnew = (Xnew .* (~(Flag4ub+Flag4lb))) + ub.*Flag4ub + lb.*Flag4lb;

            % 适应度计算（无 round）
            Xnew_Cost = fobj(Xnew, tasks, vm_powers);

            % 更新
            if Xnew_Cost < Cost(i)
                X(i,:) = Xnew;
                Cost(i) = Xnew_Cost;
                if Cost(i) < Best_score
                    Best_pos = X(i,:);
                    Best_score = Cost(i);
                end
            end

            if Cost(i) > Worst_Cost
                Worst_pos = X(i,:);
                Worst_Cost = Cost(i);
            end
        end

        Convergence_curve(it) = Best_score;
    end
end

% _________________________________________________
% Gradient Search Rule
function GSR=GradientSearchRule(ro1,Best_X,Worst_X,X,Xr1,DM,eps,Xm,Flag)
    nV = size(X,2);
    Delta = 2.*rand.*abs(Xm-X);
    Step = ((Best_X-Xr1)+Delta)/2;
    DelX = rand(1,nV).*(abs(Step));

    GSR = randn.*ro1.*(2*DelX.*X)./(Best_X-Worst_X+eps);
    if Flag == 1
        Xs = X - GSR + DM;
    else
        Xs = Best_X - GSR + DM;
    end
    yp = rand.*(0.5*(Xs+X)+rand.*DelX);
    yq = rand.*(0.5*(Xs+X)-rand.*DelX);
    GSR = randn.*ro1.*(2*DelX.*X)./(yp-yq+eps);
end

% _________________________________________________
% 初始化
function X = initialization(N, dim, ub, lb)
    if length(lb)==1
        X = rand(N, dim) .* (ub - lb) + lb;
    else
        for i=1:dim
            X(:,i) = rand(N, 1) .* (ub(i) - lb(i)) + lb(i);
        end
    end
end