%=======================================================================%
% F24_obj.m —— 云任务调度目标函数（与主实验 F24_local 完全一致）        %
%=======================================================================%
function o = F24_obj(x, tasks, vm_powers)
    dim = length(x); %#ok<NASGU>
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
