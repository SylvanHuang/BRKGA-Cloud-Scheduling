%% 云环境任务调度 - EMPA + GoCJ 真实数据集（终极无错版）
clear; clc; close all;
rng(0);

%% ===================== 1. 实验模式选择 =====================
% true = GoCJ真实数据集
% false = 合成数据集
USE_REAL_DATASET = true;

%% ===================== 2. 通用实验参数 =====================
N_VM = 20;
VM_MIPS_min = 3000;
VM_MIPS_max = 5000;
TaskList = [100,200,300,400,500,600,700,800,900,1000];
PopSize = 50;
MaxIter = 100;
RunTimes = 20;

% EMPA
FADs = 0.2;
P = 0.5;
x_max = 0.5; x_min = 0.05; alpha = 3;
gold_s = (sqrt(5)-1)/2;

% 其他算法
c1 = 2; c2 = 2; w_max = 0.9; w_min = 0.4;
b = 1;
a_sca = 2;

%% ===================== 3. 初始化 VM =====================
VM_MIPS = VM_MIPS_min + (VM_MIPS_max-VM_MIPS_min).*rand(1, N_VM);

%% ===================== 4. 安全加载 GoCJ 真实数据集（已修复）=====================
GoCJ_Tasks = [];
if USE_REAL_DATASET
    fprintf('=== 加载 GoCJ 真实数据集 ===\n');
    GoCJ_PATH = 'GoCJ/';
    fileList = dir([GoCJ_PATH '*.txt']);
    
    if isempty(fileList)
        error('请将GoCJ数据集txt文件放入 GoCJ 文件夹中！');
    end
    
    GoCJ_Tasks = cell(length(fileList), 1);
    for i = 1:length(fileList)
        data = load([GoCJ_PATH fileList(i).name]);
        GoCJ_Tasks{i} = data(:)';  % 安全读取，不限制长度
    end
    fprintf('GoCJ 数据集加载完成！\n');
end

%% ===================== 5. 主实验循环 =====================
Result_Makespan = zeros(length(TaskList), 5);
Result_DI = zeros(length(TaskList), 5);
Result_RU = zeros(length(TaskList), 5);

for t_idx = 1:length(TaskList)
    N_Task = TaskList(t_idx);
    fprintf('\n========== Task = %d ==========\n', N_Task);
    
    if USE_REAL_DATASET
        % 安全读取：自动适配文件长度，不会越界
        data_full = GoCJ_Tasks{min(t_idx, length(GoCJ_Tasks))};
        if length(data_full) >= N_Task
            Task_Length = data_full(1:N_Task);
        else
            % 自动循环补齐（论文标准做法）
            Task_Length = repmat(data_full, 1, ceil(N_Task/length(data_full)));
            Task_Length = Task_Length(1:N_Task);
        end
    else
        Task_Length = 1000 + (20000-1000).*rand(1, N_Task);
    end
    
    MakeSpan_all = zeros(RunTimes,5);
    DI_all = zeros(RunTimes,5);
    RU_all = zeros(RunTimes,5);
    
    for run = 1:RunTimes
        fprintf('  Run %d/%d\n', run, RunTimes);
        [ms1, di1, ru1] = EMPA_TaskScheduling(PopSize,MaxIter,N_Task,N_VM,Task_Length,VM_MIPS,FADs,P,x_max,x_min,alpha,gold_s);
        [ms2, di2, ru2] = GWO_TaskScheduling(PopSize,MaxIter,N_Task,N_VM,Task_Length,VM_MIPS);
        [ms3, di3, ru3] = SCA_TaskScheduling(PopSize,MaxIter,N_Task,N_VM,Task_Length,VM_MIPS,a_sca);
        [ms4, di4, ru4] = PSO_TaskScheduling(PopSize,MaxIter,N_Task,N_VM,Task_Length,VM_MIPS,c1,c2,w_max,w_min);
        [ms5, di5, ru5] = WOA_TaskScheduling(PopSize,MaxIter,N_Task,N_VM,Task_Length,VM_MIPS,b);
        
        MakeSpan_all(run,:) = [ms1,ms2,ms3,ms4,ms5];
        DI_all(run,:) = [di1,di2,di3,di4,di5];
        RU_all(run,:) = [ru1,ru2,ru3,ru4,ru5];
    end
    
    Result_Makespan(t_idx,:) = mean(MakeSpan_all,1);
    Result_DI(t_idx,:) = mean(DI_all,1);
    Result_RU(t_idx,:) = mean(RU_all,1);
end

%% ===================== 输出结果 =====================
fprintf('\n===== Makespan =====\n');
disp(array2table(Result_Makespan,'VariableNames',{'EMPA','GWO','SCA','PSO','WOA'},'RowNames',string(TaskList)));
fprintf('\n===== DI =====\n');
disp(array2table(Result_DI,'VariableNames',{'EMPA','GWO','SCA','PSO','WOA'},'RowNames',string(TaskList)));
fprintf('\n===== RU (%%) =====\n');
disp(array2table(Result_RU,'VariableNames',{'EMPA','GWO','SCA','PSO','WOA'},'RowNames',string(TaskList)));

Draw_Results(TaskList, Result_Makespan, Result_DI, Result_RU);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function [MakeSpan, DI, RU] = EMPA_TaskScheduling(PopSize, MaxIter, N_Task, N_VM, Task_Length, VM_MIPS, FADs, P, x_max, x_min, alpha, gold_s)
    Dim = N_Task; LB = 1; UB = N_VM;
    Prey = LB + (UB-LB).*rand(PopSize, Dim);
    Fitness = zeros(1,PopSize);
    for i = 1:PopSize
        Fitness(i) = Cal_Fitness(round(Prey(i,:)), Task_Length, VM_MIPS);
    end
    [BestFit, idx] = min(Fitness);
    BestPos = Prey(idx,:);
    Elite = repmat(BestPos, PopSize, 1);
    
    for Iter = 1:MaxIter
        CF = (1 - Iter/MaxIter)^(2*Iter/MaxIter);
        if Iter <= MaxIter/3
            for i = 1:PopSize
                RB = randn(1, Dim);
                step = RB .* (Elite(i,:) - RB .* Prey(i,:));
                NewPos1 = Prey(i,:) + P * rand(1,Dim) .* step;
                A = 2*rand(1,Dim)-1; C = 2*rand(1,Dim);
                D = abs(C.*BestPos - Prey(i,:));
                NewPos2 = BestPos - A.*D;
                NewPos1 = bound(NewPos1, LB, UB);
                NewPos2 = bound(NewPos2, LB, UB);
                f1 = Cal_Fitness(round(NewPos1), Task_Length, VM_MIPS);
                f2 = Cal_Fitness(round(NewPos2), Task_Length, VM_MIPS);
                if f1 < f2
                    Prey(i,:) = NewPos1;
                else
                    Prey(i,:) = NewPos2;
                end
            end
        elseif Iter > MaxIter/3 && Iter <= 2*MaxIter/3
            w = x_min + (x_max-x_min)*exp(-(alpha*Iter/MaxIter)^2);
            for i = 1:PopSize
                if i <= PopSize/2
                    RL = levy(Dim);
                    step = RL .* (Elite(i,:) - RL.*Prey(i,:));
                    Prey(i,:) = w*Prey(i,:) + P*rand(1,Dim).*step;
                else
                    RB = randn(1,Dim);
                    step = RB .* (RB.*Elite(i,:) - Prey(i,:));
                    Prey(i,:) = w*Elite(i,:) + P*CF.*step;
                end
                Prey(i,:) = bound(Prey(i,:), LB, UB);
            end
        else
            for i = 1:PopSize
                RL = levy(Dim);
                step = RL .* (RL.*Elite(i,:) - Prey(i,:));
                Prey(i,:) = Elite(i,:) + P*CF.*step;
                Prey(i,:) = bound(Prey(i,:), LB, UB);
            end
        end
        
        for i = 1:PopSize
            if rand < FADs
                U = rand(1,Dim) < 0.2;
                Prey(i,:) = Prey(i,:) + CF*(LB + rand(1,Dim).*(UB-LB)).*U;
            else
                r1 = randi(PopSize); r2 = randi(PopSize);
                Prey(i,:) = Prey(i,:) + (FADs*(1-rand)+rand)*(Prey(r1,:)-Prey(r2,:));
            end
            Prey(i,:) = bound(Prey(i,:), LB, UB);
        end
        
        for i = 1:PopSize
            R1 = rand*2*pi; R2 = rand*pi;
            c1 = -pi + (1-gold_s)*2*pi; c2 = -pi + gold_s*2*pi;
            NewPos = Prey(i,:).*abs(sin(R1)) - R2*sin(R1).*abs(c1*BestPos - c2*Prey(i,:));
            NewPos = bound(NewPos, LB, UB);
            f_old = Cal_Fitness(round(Prey(i,:)), Task_Length, VM_MIPS);
            f_new = Cal_Fitness(round(NewPos), Task_Length, VM_MIPS);
            if f_new < f_old
                Prey(i,:) = NewPos;
            end
        end
        
        for i = 1:PopSize
            Fitness(i) = Cal_Fitness(round(Prey(i,:)), Task_Length, VM_MIPS);
        end
        [CurrentBest, idx] = min(Fitness);
        if CurrentBest < BestFit
            BestFit = CurrentBest; BestPos = Prey(idx,:);
        end
        Elite = repmat(BestPos, PopSize, 1);
    end
    [MakeSpan, DI, RU] = Cal_Indicators(round(BestPos), Task_Length, VM_MIPS);
end

function fitness = Cal_Fitness(Schedule, Task_Length, VM_MIPS)
    N_VM = length(VM_MIPS); VM_ET = zeros(1,N_VM);
    for i = 1:length(Schedule)
        vm = Schedule(i);
        VM_ET(vm) = VM_ET(vm) + Task_Length(i)/VM_MIPS(vm);
    end
    fitness = max(VM_ET);
end

function [MakeSpan, DI, RU] = Cal_Indicators(Schedule, Task_Length, VM_MIPS)
    N_VM = length(VM_MIPS); VM_ET = zeros(1,N_VM);
    for i = 1:length(Schedule)
        vm = Schedule(i);
        VM_ET(vm) = VM_ET(vm) + Task_Length(i)/VM_MIPS(vm);
    end
    MakeSpan = max(VM_ET);
    VM_max = max(VM_ET); VM_min = min(VM_ET); VM_avg = mean(VM_ET);
    DI = (VM_max - VM_min)/VM_avg;
    RU = sum(VM_ET)/(MakeSpan*N_VM)*100;
end

function x = bound(x, LB, UB)
    x(x < LB) = LB; x(x > UB) = UB;
end

function L = levy(dim)
    beta = 1.5;
    sigma = (gamma(1+beta)*sin(pi*beta/2)/(gamma((1+beta)/2)*beta*2^((beta-1)/2)))^(1/beta);
    u = randn(1,dim)*sigma; v = randn(1,dim);
    L = u ./ abs(v).^(1/beta);
end

function [MakeSpan,DI,RU] = GWO_TaskScheduling(PopSize,MaxIter,N_Task,N_VM,Task_Length,VM_MIPS)
    Dim = N_Task; LB = 1; UB = N_VM;
    Pos = LB + (UB-LB).*rand(PopSize,Dim);
    Fit = zeros(1,PopSize);
    for i = 1:PopSize
        Fit(i) = Cal_Fitness(round(Pos(i,:)),Task_Length,VM_MIPS);
    end
    
    [~, sorted_idx] = sort(Fit);
    Alpha_pos = Pos(sorted_idx(1),:);
    Beta_pos  = Pos(sorted_idx(2),:);
    Delta_pos= Pos(sorted_idx(3),:);
    
    for Iter = 1:MaxIter
        a = 2 - Iter*(2/MaxIter);
        for i = 1:PopSize
            for d = 1:Dim
                A1 = 2*a*rand - a; C1 = 2*rand;
                D_alpha = abs(C1*Alpha_pos(d)-Pos(i,d));
                X1 = Alpha_pos(d) - A1*D_alpha;
                
                A2 = 2*a*rand - a; C2 = 2*rand;
                D_beta = abs(C2*Beta_pos(d)-Pos(i,d));
                X2 = Beta_pos(d) - A2*D_beta;
                
                A3 = 2*a*rand - a; C3 = 2*rand;
                D_delta = abs(C3*Delta_pos(d)-Pos(i,d));
                X3 = Delta_pos(d) - A3*D_delta;
                
                Pos(i,d) = (X1+X2+X3)/3;
            end
            Pos(i,:) = bound(Pos(i,:),LB,UB);
            Fit(i) = Cal_Fitness(round(Pos(i,:)),Task_Length,VM_MIPS);
        end
        [~, sorted_idx] = sort(Fit);
        Alpha_pos = Pos(sorted_idx(1),:);
        Beta_pos  = Pos(sorted_idx(2),:);
        Delta_pos= Pos(sorted_idx(3),:);
    end
    [MakeSpan,DI,RU] = Cal_Indicators(round(Alpha_pos),Task_Length,VM_MIPS);
end

function [MakeSpan,DI,RU] = SCA_TaskScheduling(PopSize,MaxIter,N_Task,N_VM,Task_Length,VM_MIPS,a)
    Dim = N_Task; LB = 1; UB = N_VM;
    Pos = LB + (UB-LB).*rand(PopSize,Dim);
    Fit = zeros(1,PopSize);
    for i = 1:PopSize
        Fit(i) = Cal_Fitness(round(Pos(i,:)),Task_Length,VM_MIPS);
    end
    [BestFit,idx] = min(Fit); BestPos = Pos(idx,:);
    
    for Iter = 1:MaxIter
        r1 = a - Iter*(a/MaxIter);
        for i = 1:PopSize
            for d = 1:Dim
                r2 = rand*2*pi; r3 = 2*rand; r4 = rand;
                if r4 < 0.5
                    Pos(i,d) = Pos(i,d) + r1*sin(r2)*abs(r3*BestPos(d)-Pos(i,d));
                else
                    Pos(i,d) = Pos(i,d) + r1*cos(r2)*abs(r3*BestPos(d)-Pos(i,d));
                end
            end
            Pos(i,:) = bound(Pos(i,:),LB,UB);
            Fit(i) = Cal_Fitness(round(Pos(i,:)),Task_Length,VM_MIPS);
        end
        [curBest,idx] = min(Fit);
        if curBest < BestFit
            BestFit = curBest; BestPos = Pos(idx,:);
        end
    end
    [MakeSpan,DI,RU] = Cal_Indicators(round(BestPos),Task_Length,VM_MIPS);
end

function [MakeSpan,DI,RU] = PSO_TaskScheduling(PopSize,MaxIter,N_Task,N_VM,Task_Length,VM_MIPS,c1,c2,w_max,w_min)
    Dim = N_Task; LB = 1; UB = N_VM;
    Pos = LB + (UB-LB).*rand(PopSize,Dim);
    Vel = zeros(PopSize,Dim);
    Fit = zeros(1,PopSize);
    pBest = zeros(size(Pos));
    pFit = zeros(1,PopSize);
    
    for i = 1:PopSize
        Fit(i) = Cal_Fitness(round(Pos(i,:)),Task_Length,VM_MIPS);
        pBest(i,:) = Pos(i,:);
        pFit(i) = Fit(i);
    end
    [BestFit,idx] = min(Fit); gBest = Pos(idx,:);
    
    for Iter = 1:MaxIter
        w = w_max - Iter*(w_max-w_min)/MaxIter;
        for i = 1:PopSize
            Vel(i,:) = w*Vel(i,:) + c1*rand.*(pBest(i,:)-Pos(i,:)) + c2*rand.*(gBest-Pos(i,:));
            Pos(i,:) = Pos(i,:) + Vel(i,:);
            Pos(i,:) = bound(Pos(i,:),LB,UB);
            Fit(i) = Cal_Fitness(round(Pos(i,:)),Task_Length,VM_MIPS);
            if Fit(i) < pFit(i)
                pBest(i,:) = Pos(i,:); pFit(i) = Fit(i);
            end
        end
        [curBest,idx] = min(pFit);
        if curBest < BestFit
            BestFit = curBest; gBest = pBest(idx,:);
        end
    end
    [MakeSpan,DI,RU] = Cal_Indicators(round(gBest),Task_Length,VM_MIPS);
end

function [MakeSpan,DI,RU] = WOA_TaskScheduling(PopSize,MaxIter,N_Task,N_VM,Task_Length,VM_MIPS,b)
    Dim = N_Task; LB = 1; UB = N_VM;
    Pos = LB + (UB-LB).*rand(PopSize,Dim);
    Fit = zeros(1,PopSize);
    for i = 1:PopSize
        Fit(i) = Cal_Fitness(round(Pos(i,:)),Task_Length,VM_MIPS);
    end
    [BestFit,idx] = min(Fit); BestPos = Pos(idx,:);
    
    for Iter = 1:MaxIter
        a = 2 - Iter*(2/MaxIter);
        for i = 1:PopSize
            p = rand;
            if p < 0.5
                A = 2*a*rand - a;
                if abs(A) < 1
                    C = 2*rand;
                    D = abs(C*BestPos - Pos(i,:));
                    Pos(i,:) = BestPos - A*D;
                else
                    rand_idx = randi(PopSize);
                    C = 2*rand;
                    D = abs(C*Pos(rand_idx,:) - Pos(i,:));
                    Pos(i,:) = Pos(rand_idx,:) - A*D;
                end
            else
                l = -1 + 2*rand;
                D = abs(BestPos - Pos(i,:));
                Pos(i,:) = D*exp(b*l).*cos(2*pi*l) + BestPos;
            end
            Pos(i,:) = bound(Pos(i,:),LB,UB);
            Fit(i) = Cal_Fitness(round(Pos(i,:)),Task_Length,VM_MIPS);
        end
        [curBest,idx] = min(Fit);
        if curBest < BestFit
            BestFit = curBest; BestPos = Pos(idx,:);
        end
    end
    [MakeSpan,DI,RU] = Cal_Indicators(round(BestPos),Task_Length,VM_MIPS);
end

function Draw_Results(TaskList,MS,DI,RU)
    figure('Position',[100,100,900,700]);
    colors = {'r-o','b-s','g-^','m-d','c-p'};
    names = {'EMPA','GWO','SCA','PSO','WOA'};
    
    subplot(3,1,1); hold on; grid on;
    for j = 1:5; plot(TaskList,MS(:,j),colors{j},'LineWidth',1.5,'MarkerSize',4); end
    xlabel('Tasks'); ylabel('Makespan'); legend(names); title('Makespan');
    
    subplot(3,1,2); hold on; grid on;
    for j = 1:5; plot(TaskList,DI(:,j),colors{j},'LineWidth',1.5,'MarkerSize',4); end
    xlabel('Tasks'); ylabel('DI'); title('Degree of Imbalance');
    
    subplot(3,1,3); hold on; grid on;
    for j = 1:5; plot(TaskList,RU(:,j),colors{j},'LineWidth',1.5,'MarkerSize',4); end
    xlabel('Tasks'); ylabel('RU (%)'); title('Resource Utilization');
    set(gcf,'color','w');
end