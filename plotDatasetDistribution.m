% read all GoCJ datasets to a vector and then plot the pie chart
% to represent the %distribution of the size of tasks in all the datasets
GoCJ_vector = []; 
for dim = 100:100:1000 
    GoCJ_matrix_filename = sprintf('GoCJ_Dataset_%d.txt', dim); 
    GoCJ_matrix = readmatrix(GoCJ_matrix_filename); 
    GoCJ_vector = [GoCJ_vector; GoCJ_matrix]; 
end 

length = size(GoCJ_vector, 1); 
small = 0; 
medium = 0; 
large = 0; 
extralarge = 0; 
huge = 0; 

for i = 1:length 
    if GoCJ_vector(i) >= 15000 && GoCJ_vector(i) <= 55000 
        small = small + 1; 
    end 
    if GoCJ_vector(i) >= 59000 && GoCJ_vector(i) <= 99000 
        medium = medium + 1; 
    end 
    if GoCJ_vector(i) >= 101000 && GoCJ_vector(i) <= 135000 
        large = large + 1; 
    end 
    if GoCJ_vector(i) >= 150000 && GoCJ_vector(i) <= 337500 
        extralarge = extralarge + 1; 
    end 
    if GoCJ_vector(i) >= 525000 && GoCJ_vector(i) <= 900000 
        huge = huge + 1; 
    end 
end 

sum_val = small + medium + large + extralarge + huge; 
percentage = [small/sum_val, medium/sum_val, large/sum_val, ...
              extralarge/sum_val, huge/sum_val]; 

y = percentage; 

% ====================== 饼状图部分（无标题） ======================
figure('Color','w');

YData = y * 100;

% 创建带百分比的标签
labels1 = strcat(num2str(YData(1)), '%');
labels2 = strcat(num2str(YData(2)), '%');
labels3 = strcat(num2str(YData(3)), '%');
labels4 = strcat(num2str(YData(4)), '%');
labels5 = strcat(num2str(YData(5)), '%');

pie_labels = {['Small ' labels1], ...
              ['Medium ' labels2], ...
              ['Large ' labels3], ...
              ['Extra Large ' labels4], ...
              ['Huge ' labels5]};

pie(y, pie_labels);

set(findobj(gca,'Type','text'),'FontSize',10.5);   % 标签字体再微调，避免向右伸展过多

% ====================== 关键修复：彻底解决右边+上下空白过多 ======================
ax = gca;

% 精确控制饼图在画布中的位置（左边少留、右边留够标签空间、上下几乎占满）
ax.Position = [0.06 0.06 0.73 0.88];   % 重点：width加大到0.73（右边留白减少）、height加大到0.88（上下空白压缩）

% ====================== 使用 exportgraphics 自动紧凑裁剪（MATLAB R2020a 及以上推荐） ======================
% 这比 print + PaperPosition 更智能，会自动去除所有多余白边
exportgraphics(gcf, 'GoCJ_task_size_distribution.eps', ...
    'ContentType', 'vector', ...      % 矢量 EPS
    'Resolution', 300);

exportgraphics(gcf, 'GoCJ_task_size_distribution.png', ...
    'ContentType', 'image', ...       % 高清 PNG
    'Resolution', 300);

disp('✅ 已成功导出（右边+上下空白已自动彻底清除）：');
disp('   GoCJ_task_size_distribution.eps');
disp('   GoCJ_task_size_distribution.png');