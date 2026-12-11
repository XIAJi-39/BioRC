% 基于WAV文件的语音识别MATLAB代码
clear all; close all; clc;

% %% 设置路径和参数
% % 设置包含WAV文件的文件夹路径
% dataFolder = '/Users/xiaji/Desktop/王培论文/free-spoken-digit-dataset/recordings'; % 请替换为你的WAV文件路径
% 
% % 确保文件夹存在
% if ~isfolder(dataFolder)
%     error('文件夹不存在，请检查路径: %s', dataFolder);
% end
% 
% % 获取所有WAV文件
% % wavFiles = dir(fullfile(dataFolder, '*.wav'));
% wavFiles = dir(fullfile(dataFolder, '*.wav'));
% % 移除文件夹（包括当前目录和父目录，以及其他可能意外匹配的文件夹）
% wavFiles = wavFiles(~[wavFiles.isdir]);
% if isempty(wavFiles)
%     error('在指定文件夹中未找到WAV文件: %s', dataFolder);
% end
% 
% fprintf('找到 %d 个WAV文件\n', length(wavFiles));
% 
% % 音频参数
% fs = 8000; % 目标采样率，如果不是这个值将会被重采样
% 
% % MFCC参数
% frameLength = 0.025; % 帧长25ms
% frameOverlap = 0.010; % 帧移10ms
% numCoeffs = 14; % MFCC系数数量
% 
% %% 加载和处理WAV文件
% % 创建存储特征和标签的容器
% features = [];
% labels = [];
% 
% % 处理每个WAV文件
% for i = 1:length(wavFiles)
%     % 获取文件名和路径
%     filename = wavFiles(i).name;
%     filepath = fullfile(dataFolder, filename);
% 
%     % 从文件名提取标签（假设文件名格式为"label_xxx.wav"）
%     [~, name, ~] = fileparts(filename);
%     labelParts = split(name, '_');
%     if length(labelParts) >= 1
%         label = labelParts{1};
%     else
%         label = 'unknown';
%     end
% 
%     fprintf('处理文件 %d/%d: %s (标签: %s)\n', i, length(wavFiles), filename, label);
% 
%     % 读取音频文件
%     try
%         [audioIn, originalFs] = audioread(filepath);
% 
%         % 转换为单声道（如果是立体声）
%         if size(audioIn, 2) > 1
%             audioIn = mean(audioIn, 2);
%         end
% 
%         % 重采样到目标采样率（如果需要）
%         if originalFs ~= fs
%             audioIn = resample(audioIn, fs, originalFs);
%         end
% 
%         % 归一化音频
%         audioIn = audioIn / max(abs(audioIn));
% 
%         % 提取MFCC特征
%         % mfccs = extractMFCC(audioIn, fs, frameLength, frameOverlap, numCoeffs);
%         % 使用MATLAB内置的mfcc函数提取特征
%         mfccs = mfcc(audioIn, fs);
% 
%         % 将MFCC序列转换为固定长度（通过截断或填充）
%         desiredLength = 230; % 目标序列长度
%         if size(mfccs, 1) > desiredLength
%             mfccs = mfccs(1:desiredLength, :);
%         else
%             padding = zeros(desiredLength - size(mfccs, 1), numCoeffs);
%             mfccs = [mfccs; padding];
%         end
% 
%         % 存储特征和标签
%         features = cat(3, features, mfccs');
%         labels = [labels; string(label)];
% 
%     catch ME
%         fprintf('处理文件 %s 时出错: %s\n', filename, ME.message);
%     end
% end
% 
% % 检查是否有有效数据
% if isempty(features)
%     error('没有成功处理任何WAV文件');
% end
% 
% % 转换为适合ESN的格式: [特征维度, 时间步长, 样本数]
% [numFeatures, seqLength, numSamples] = size(features);
% fprintf('特征维度: %d, 序列长度: %d, 样本数量: %d\n', numFeatures, seqLength, numSamples);
% % 保存数据
% save('labels1.mat','labels')
% save('numSamples1.mat','numSamples')
% save('features1.mat','features')
% save('numFeatures1.mat','numFeatures')
% % for i=1:3000
% % A(:,i)=features(:,end,i);
% % end
% % max(abs(A(:)))

%% 准备训练和测试数据
% 加载数据
load('labels1.mat')
load('numSamples1.mat')
load('features1.mat')
load('numFeatures1.mat')
load('idx.mat')
% 获取唯一标签
uniqueLabels = unique(labels);
numClasses = length(uniqueLabels);
fprintf('发现 %d 个类别: %s\n', numClasses, strjoin(uniqueLabels, ', '));

% 打乱数据顺序
% rng(40); % 设置随机种子以确保可重复性
% idx = randperm(numSamples);
features = features(:, :, idx);
labels = labels(idx);

% 划分训练集和测试集
trainRatio = 0.5;
numTrain = floor(trainRatio * numSamples);
numTest = numSamples - numTrain;

% for i = 1:numSamples
%     features(:, :, i) = mapminmax(features(:,:,i),0,1);
% end
% A = features;
% features = (A - min(A(:))) / (max(A(:)) - min(A(:)));
trainFeatures = features(:, :, 1:numTrain);
trainLabels = labels(1:numTrain);
testFeatures = features(:, :, numTrain+1:end);
testLabels = labels(numTrain+1:end);

% 将标签转换为one-hot编码
labelIndices = zeros(numSamples, 1);
for i = 1:numSamples
    labelIndices(i) = find(uniqueLabels == labels(i));
end

trainLabelsOneHot = zeros(numClasses, numTrain);
for i = 1:numTrain
    trainLabelsOneHot(labelIndices(i), i) = 1;
end

testLabelsOneHot = zeros(numClasses, numTest);
for i = 1:numTest
    testLabelsOneHot(labelIndices(numTrain+i), i) = 1;
end

%% 设置和训练ESN模型
load('consensus.mat')
% re-order
[m11, n11] = size(W);
shuffled = zeros(m11,3*n11);
for i = 1:3
    shuffled_W = W;
    shuffled_num = randi([1,100]);
    for j = 1:shuffled_num
        idx = randperm(m11*n11);
        shuffled_W = shuffled_W(idx);
    end
    shuffled(:,(i-1)*n11+1:i*n11) = reshape(shuffled_W, m11, n11);
end

sr = 0.2:0.2:20;
% sr = 1;
bio_train_ac = zeros(10,length(sr));
ran1_train_ac = zeros(10,length(sr));
ran2_train_ac = zeros(10,length(sr));
ran3_train_ac = zeros(10,length(sr));
bio_test_ac = zeros(10,length(sr));
ran1_test_ac = zeros(10,length(sr));
ran2_test_ac = zeros(10,length(sr));
ran3_test_ac = zeros(10,length(sr));
count_bio = zeros(10,length(sr));
count_ran1 = zeros(10,length(sr));
count_ran2 = zeros(10,length(sr));
count_ran3 = zeros(10,length(sr));
count_bio_train = zeros(10,length(sr));
count_ran1_train = zeros(10,length(sr));
count_ran2_train = zeros(10,length(sr));
count_ran3_train = zeros(10,length(sr));

for ii = 1:length(sr)
    pbj = sr(ii);
    W = W .* ( pbj /max(abs(eig(W))));
    for i = 1:3
        shuffled_W = shuffled(:,(i-1)*n11+1:i*n11);
        shuffled_W = shuffled_W .* ( pbj /max(abs(eig(shuffled_W))));
        shuffled(:,(i-1)*n11+1:i*n11) = shuffled_W;
    end
    inSize = size(features,1);
    outSize = size(trainLabelsOneHot,1);
    resSize = size(W,1);
    a = 0.05;
    IS = 3;

    for jj = 1:50

        Win = IS*(rand(resSize,1+inSize)-0.5);
        % b = 0.5*rand(inSize,1);

        %% 训练ESN模型
        fprintf('训练ESN...\n');
        output_val = zeros(resSize,numTrain);
        output_range = [-0.9, 0.9];
        %% bio-rc
        X = zeros(1+resSize+inSize,numTrain);
        % X = zeros(1+resSize,numTrain);
        for i = 1:numTrain
            r = zeros(resSize,1);
            col_norms = vecnorm(trainFeatures(:,:,i), 2, 1);  % 计算每列的2-范数
            zero_cols = find(col_norms == 0, 1, 'first');  % 找到第一个0范数的列
            A = trainFeatures(:,1:zero_cols-1,i);
            Data = (A - min(A(:))) / (max(A(:)) - min(A(:)));
            % [Data,PS] = mapminmax(trainFeatures(:,1:zero_cols-1,i),0,1);
            for t = 1:zero_cols-1
                u = Data(:,t);
                output_val(:,i) = tanh( Win*[1;u] + W*r );
                r = (1-a)*r + a*tanh( Win*[1;u] + W*r );
            end
            X(:,i) = [1;u;r];
            % X(:,i) = [1;r];
        end
        count_bio_train(jj,ii) = sum(output_val(:) >= output_range(1) & output_val(:) <= output_range(2));

        reg = 1e-8;
        Wout = ((X*X' + reg*eye(1+resSize+inSize)) \ (X*trainLabelsOneHot'))';
        train_output = Wout * X;
        train_expOutput = exp(train_output - max(train_output));
        train_probabilities = train_expOutput ./ sum(train_expOutput);
        [~, predictedIndices] = max(train_probabilities);
        train_predictedLabels = uniqueLabels(predictedIndices);
        train_accuracy = sum(train_predictedLabels == trainLabels) / numTrain;
        fprintf('BioRC训练集准确率: %.2f%%\n', train_accuracy * 100);
        bio_train_ac(jj,ii) = train_accuracy;

        %% ran-rc1
        shuffled_W = shuffled(:,1:n11);
        X = zeros(1+resSize+inSize,numTrain);
        for i = 1:numTrain
            r = zeros(resSize,1);
            col_norms = vecnorm(trainFeatures(:,:,i), 2, 1);  % 计算每列的2-范数
            zero_cols = find(col_norms == 0, 1, 'first');  % 找到第一个0范数的列
            A = trainFeatures(:,1:zero_cols-1,i);
            Data = (A - min(A(:))) / (max(A(:)) - min(A(:)));
            % [Data,PS] = mapminmax(trainFeatures(:,1:zero_cols-1,i),0,1);
            for t = 1:zero_cols-1
                u = Data(:,t);
                output_val(:,i) = tanh( Win*[1;u] + shuffled_W*r );
                r = (1-a)*r + a*tanh( Win*[1;u] + shuffled_W*r );
            end
            X(:,i) = [1;u;r];
        end
        count_ran1_train(jj,ii) = sum(output_val(:) >= output_range(1) & output_val(:) <= output_range(2));

        % reg = 1e-8;
        Wout_ran1 = ((X*X' + reg*eye(1+resSize+inSize)) \ (X*trainLabelsOneHot'))';
        train_output = Wout_ran1 * X;
        train_expOutput = exp(train_output - max(train_output));
        train_probabilities = train_expOutput ./ sum(train_expOutput);
        [~, predictedIndices] = max(train_probabilities);
        train_predictedLabels = uniqueLabels(predictedIndices);
        train_accuracy = sum(train_predictedLabels == trainLabels) / numTrain;
        fprintf('RanRC_1训练集准确率: %.2f%%\n', train_accuracy * 100);
        ran1_train_ac(jj,ii) = train_accuracy;

        %% ran-rc2
        shuffled_W = shuffled(:,n11+1:2*n11);
        X = zeros(1+resSize+inSize,numTrain);
        for i = 1:numTrain
            r = zeros(resSize,1);
            col_norms = vecnorm(trainFeatures(:,:,i), 2, 1);  % 计算每列的2-范数
            zero_cols = find(col_norms == 0, 1, 'first');  % 找到第一个0范数的列
            A = trainFeatures(:,1:zero_cols-1,i);
            Data = (A - min(A(:))) / (max(A(:)) - min(A(:)));
            % [Data,PS] = mapminmax(trainFeatures(:,1:zero_cols-1,i),0,1);
            for t = 1:zero_cols-1
                u = Data(:,t);
                output_val(:,i) = tanh( Win*[1;u] + shuffled_W*r );
                r = (1-a)*r + a*tanh( Win*[1;u] + shuffled_W*r );
            end
            X(:,i) = [1;u;r];
        end
        count_ran2_train(jj,ii) = sum(output_val(:) >= output_range(1) & output_val(:) <= output_range(2));

        % reg = 1e-8;
        Wout_ran2 = ((X*X' + reg*eye(1+resSize+inSize)) \ (X*trainLabelsOneHot'))';
        train_output = Wout_ran2 * X;
        train_expOutput = exp(train_output - max(train_output));
        train_probabilities = train_expOutput ./ sum(train_expOutput);
        [~, predictedIndices] = max(train_probabilities);
        train_predictedLabels = uniqueLabels(predictedIndices);
        train_accuracy = sum(train_predictedLabels == trainLabels) / numTrain;
        fprintf('RanRC_2训练集准确率: %.2f%%\n', train_accuracy * 100);
        ran2_train_ac(jj,ii) = train_accuracy;

        %% ran-rc3
        shuffled_W = shuffled(:,2*n11+1:3*n11);
        X = zeros(1+resSize+inSize,numTrain);
        for i = 1:numTrain
            r = zeros(resSize,1);
            col_norms = vecnorm(trainFeatures(:,:,i), 2, 1);  % 计算每列的2-范数
            zero_cols = find(col_norms == 0, 1, 'first');  % 找到第一个0范数的列
            A = trainFeatures(:,1:zero_cols-1,i);
            Data = (A - min(A(:))) / (max(A(:)) - min(A(:)));
            % [Data,PS] = mapminmax(trainFeatures(:,1:zero_cols-1,i),0,1);
            for t = 1:zero_cols-1
               u = Data(:,t);
                output_val(:,i) = tanh( Win*[1;u] + shuffled_W*r );
                r = (1-a)*r + a*tanh( Win*[1;u] + shuffled_W*r );
            end
            X(:,i) = [1;u;r];
        end
        count_ran3_train(jj,ii) = sum(output_val(:) >= output_range(1) & output_val(:) <= output_range(2));

        % reg = 1e-8;
        Wout_ran3 = ((X*X' + reg*eye(1+resSize+inSize)) \ (X*trainLabelsOneHot'))';
        train_output = Wout_ran3 * X;
        train_expOutput = exp(train_output - max(train_output));
        train_probabilities = train_expOutput ./ sum(train_expOutput);
        [~, predictedIndices] = max(train_probabilities);
        train_predictedLabels = uniqueLabels(predictedIndices);
        train_accuracy = sum(train_predictedLabels == trainLabels) / numTrain;
        fprintf('RanRC_3训练集准确率: %.2f%%\n', train_accuracy * 100);
        ran3_train_ac(jj,ii) = train_accuracy;

        %% 测试ESN模型
        fprintf('测试ESN...\n');
        output_val = zeros(resSize,numTest);
        % output_range = [-0.9, 0.9];
        %% bio-rc
        X = zeros(1+resSize+inSize,numTest);
        for i = 1:numTest
            r = zeros(resSize,1);
            col_norms = vecnorm(testFeatures(:,:,i), 2, 1);  % 计算每列的2-范数
            zero_cols = find(col_norms == 0, 1, 'first');  % 找到第一个0范数的列
            A = testFeatures(:,1:zero_cols-1,i);
            Data = (A - min(A(:))) / (max(A(:)) - min(A(:)));
            % [Data,PS] = mapminmax(testFeatures(:,1:zero_cols-1,i),0,1);
            for t = 1:zero_cols-1
                u = Data(:,t);
                output_val(:,i) = tanh( Win*[1;u] + W*r );
                r = (1-a)*r + a*tanh( Win*[1;u] + W*r );
            end
            X(:,i) = [1;u;r];
        end
        count_bio(jj,ii) = sum(output_val(:) >= output_range(1) & output_val(:) <= output_range(2));
        % 计算输出
        output = Wout * X;
        % 应用softmax获取概率
        expOutput = exp(output - max(output));
        probabilities = expOutput ./ sum(expOutput);
        % 获取预测标签
        [~, predictedIndices] = max(probabilities);
        predictedLabels = uniqueLabels(predictedIndices);

        %% 评估模型性能
        % 计算准确率
        accuracy = sum(predictedLabels == testLabels) / numTest;
        fprintf('BioRC测试集准确率: %.2f%%\n', accuracy * 100);
        bio_test_ac(jj,ii) = accuracy;

        %% ran-rc1
        shuffled_W = shuffled(:,1:n11);
        X = zeros(1+resSize+inSize,numTest);
        for i = 1:numTest
            r = zeros(resSize,1);
            col_norms = vecnorm(testFeatures(:,:,i), 2, 1);  % 计算每列的2-范数
            zero_cols = find(col_norms == 0, 1, 'first');  % 找到第一个0范数的列
            A = testFeatures(:,1:zero_cols-1,i);
            Data = (A - min(A(:))) / (max(A(:)) - min(A(:)));
            % [Data,PS] = mapminmax(testFeatures(:,1:zero_cols-1,i),0,1);
            for t = 1:zero_cols-1
                u = Data(:,t);
                output_val(:,i) = tanh( Win*[1;u] + shuffled_W*r );
                r = (1-a)*r + a*tanh( Win*[1;u] + shuffled_W*r );
            end
            X(:,i) = [1;u;r];
        end
        count_ran1(jj,ii) = sum(output_val(:) >= output_range(1) & output_val(:) <= output_range(2));
        output = Wout_ran1 * X;
        expOutput = exp(output - max(output));
        probabilities = expOutput ./ sum(expOutput);
        [~, predictedIndices] = max(probabilities);
        predictedLabels = uniqueLabels(predictedIndices);
        accuracy = sum(predictedLabels == testLabels) / numTest;
        fprintf('RanRC_1测试集准确率: %.2f%%\n', accuracy * 100);
        ran1_test_ac(jj,ii) = accuracy;

        %% ran-rc2
        shuffled_W = shuffled(:,n11+1:2*n11);
        X = zeros(1+resSize+inSize,numTest);
        for i = 1:numTest
            r = zeros(resSize,1);
            col_norms = vecnorm(testFeatures(:,:,i), 2, 1);  % 计算每列的2-范数
            zero_cols = find(col_norms == 0, 1, 'first');  % 找到第一个0范数的列
            A = testFeatures(:,1:zero_cols-1,i);
            Data = (A - min(A(:))) / (max(A(:)) - min(A(:)));
            % [Data,PS] = mapminmax(testFeatures(:,1:zero_cols-1,i),0,1);
            for t = 1:zero_cols-1
                u = Data(:,t);
                output_val(:,i) = tanh( Win*[1;u] + shuffled_W*r );
                r = (1-a)*r + a*tanh( Win*[1;u] + shuffled_W*r );
            end
            X(:,i) = [1;u;r];
        end
        count_ran2(jj,ii) = sum(output_val(:) >= output_range(1) & output_val(:) <= output_range(2));
        output = Wout_ran2 * X;
        expOutput = exp(output - max(output));
        probabilities = expOutput ./ sum(expOutput);
        [~, predictedIndices] = max(probabilities);
        predictedLabels = uniqueLabels(predictedIndices);
        accuracy = sum(predictedLabels == testLabels) / numTest;
        fprintf('RanRC_2测试集准确率: %.2f%%\n', accuracy * 100);
        ran2_test_ac(jj,ii) = accuracy;

        %% ran-rc3
        shuffled_W = shuffled(:,2*n11+1:3*n11);
        X = zeros(1+resSize+inSize,numTest);
        for i = 1:numTest
            r = zeros(resSize,1);
            col_norms = vecnorm(testFeatures(:,:,i), 2, 1);  % 计算每列的2-范数
            zero_cols = find(col_norms == 0, 1, 'first');  % 找到第一个0范数的列
            A = testFeatures(:,1:zero_cols-1,i);
            Data = (A - min(A(:))) / (max(A(:)) - min(A(:)));
            % [Data,PS] = mapminmax(testFeatures(:,1:zero_cols-1,i),0,1);
            for t = 1:zero_cols-1
                u = Data(:,t);
                output_val(:,i) = tanh( Win*[1;u] + shuffled_W*r );
                r = (1-a)*r + a*tanh( Win*[1;u] + shuffled_W*r );
            end
            X(:,i) = [1;u;r];
        end
        count_ran3(jj,ii) = sum(output_val(:) >= output_range(1) & output_val(:) <= output_range(2));
        output = Wout_ran3 * X;
        expOutput = exp(output - max(output));
        probabilities = expOutput ./ sum(expOutput);
        [~, predictedIndices] = max(probabilities);
        predictedLabels = uniqueLabels(predictedIndices);
        accuracy = sum(predictedLabels == testLabels) / numTest;
        fprintf('RanRC_3测试集准确率: %.2f%%\n', accuracy * 100);
        ran3_test_ac(jj,ii) = accuracy;
    end
end

% figure
% plot(sr,bio_train_ac)
% hold on
% plot(sr,ran1_train_ac)
% hold on
% plot(sr,ran2_train_ac)
% hold on
% plot(sr,ran3_train_ac)
%
% figure
% plot(sr,bio_test_ac)
% hold on
% plot(sr,ran1_test_ac)
% hold on
% plot(sr,ran2_test_ac)
% hold on
% plot(sr,ran3_test_ac)

save('Bio_count_in_range_test.mat','count_bio')
save('Ran_count_in_range_test.mat','count_ran1')
save('Ran1_count_in_range_test.mat','count_ran2')
save('Ran2_count_in_range_test.mat','count_ran3')

save('Bio_count_in_range_train.mat','count_bio_train')
save('Ran_count_in_range_train.mat','count_ran1_train')
save('Ran1_count_in_range_train.mat','count_ran2_train')
save('Ran2_count_in_range_train.mat','count_ran3_train')

save('Bio_accuracy_test.mat','bio_test_ac')
save('Ran_accuracy_test.mat.mat','ran1_test_ac')
save('Ran1_accuracy_test.mat.mat','ran2_test_ac')
save('Ran2_accuracy_test.mat.mat','ran3_test_ac')

save('Bio_accuracy_train.mat','bio_train_ac')
save('Ran_accuracy_train.mat.mat','ran1_train_ac')
save('Ran1_accuracy_train.mat.mat','ran2_train_ac')
save('Ran2_accuracy_train.mat.mat','ran3_train_ac')

r_values = sr;
figure
boxplot(1-bio_train_ac, 'Widths', 0.5, 'Symbol', 'o', 'OutlierSize', 5, 'color', [66 / 255, 188 / 255, 255 / 255]);
hold on;
boxplot(1-ran1_train_ac, 'Widths', 0.5, 'Symbol', 's', 'OutlierSize', 5, 'color', [200 / 255, 53 / 255, 254/ 255]);
hold on;
boxplot(1-ran2_train_ac, 'Widths', 0.5, 'Symbol', 's', 'OutlierSize', 5, 'color', [1, 0.7, 0]);
hold on;
boxplot(1-ran3_train_ac, 'Widths', 0.5, 'Symbol', 's', 'OutlierSize', 5, 'color', [0, 0.8, 0.6]);
hold on;
plot(mean(1-bio_train_ac));
hold on;
plot(mean([1-ran1_train_ac;1-ran2_train_ac;1-ran3_train_ac]));
hold on;
h1 = plot(nan, nan, 'o', 'MarkerSize', 8, 'Color', [66 / 255, 188 / 255, 255 / 255]);
h2 = plot(nan, nan, 's', 'MarkerSize', 8, 'Color', [200 / 255, 53 / 255, 254/ 255]);
h3 = plot(nan, nan, 's', 'MarkerSize', 8, 'Color', [1, 0.7, 0]);
h4 = plot(nan, nan, 's', 'MarkerSize', 8, 'Color', [0, 0.8, 0.6]);
legend([h1, h2, h3, h4], {'BioRC', 'RanRC1', 'RanRC2', 'RanRC3'});
% xticks(1:2:numel(r_values));
% xticklabels([0.2:0.4:6]);
xlabel('r values');
ylabel('training accuracy');
% set(gca, 'YScale', 'log');
set(gcf, 'Position', [100, 100, 800, 400]);
hold off;

figure
boxplot(1-bio_test_ac, 'Widths', 0.5, 'Symbol', 'o', 'OutlierSize', 5, 'color', [66 / 255, 188 / 255, 255 / 255]);
hold on;
boxplot(1-ran1_test_ac, 'Widths', 0.5, 'Symbol', 's', 'OutlierSize', 5, 'color', [200 / 255, 53 / 255, 254/ 255]);
hold on;
boxplot(1-ran2_test_ac, 'Widths', 0.5, 'Symbol', 's', 'OutlierSize', 5, 'color', [1, 0.7, 0]);
hold on;
boxplot(1-ran3_test_ac, 'Widths', 0.5, 'Symbol', 's', 'OutlierSize', 5, 'color', [0, 0.8, 0.6]);
hold on;
plot(mean(1-bio_test_ac));
hold on;
plot(mean([1-ran1_test_ac;1-ran2_test_ac;1-ran3_test_ac]));
hold on;
h1 = plot(nan, nan, 'o', 'MarkerSize', 8, 'Color', [66 / 255, 188 / 255, 255 / 255]);
h2 = plot(nan, nan, 's', 'MarkerSize', 8, 'Color', [200 / 255, 53 / 255, 254/ 255]);
h3 = plot(nan, nan, 's', 'MarkerSize', 8, 'Color', [1, 0.7, 0]);
h4 = plot(nan, nan, 's', 'MarkerSize', 8, 'Color', [0, 0.8, 0.6]);
legend([h1, h2, h3, h4], {'BioRC', 'RanRC1', 'RanRC2', 'RanRC3'});
% xticks(1:2:numel(r_values));
% xticklabels([0.2:0.4:6]);
xlabel('r values');
ylabel('testing accuracy');
% set(gca, 'YScale', 'log');
set(gcf, 'Position', [100, 100, 800, 400]);
hold off;




% % 计算混淆矩阵
% confusionMat = confusionmat(testLabels, predictedLabels');
% disp('混淆矩阵:');
% disp(confusionMat);
%
% % 可视化混淆矩阵
% figure;
% confusionchart(testLabels, predictedLabels');
% title('语音识别混淆矩阵');
%
% % 计算并显示各类别准确率
% classAccuracy = zeros(numClasses, 1);
% for i = 1:numClasses
%     classIdx = testLabels == uniqueLabels(i);
%     if any(classIdx)
%         classAccuracy(i) = sum(predictedLabels(classIdx) == testLabels(classIdx)) / sum(classIdx);
%         fprintf('%s: %.2f%%\n', string(uniqueLabels(i)), classAccuracy(i) * 100);
%     else
%         fprintf('%s: 无测试样本\n', string(uniqueLabels(i)));
%     end
% end
%
% %% 演示识别新语音文件
% % 选择测试集中的一个样本进行演示
% demoIdx = randi(numTest);
% demoFeatures = testFeatures(:, :, demoIdx);
% demoState = collectReservoirStates(demoFeatures, Win, W, leakingRate, reservoirSize);
% demoStateWithBias = [1; demoState];
% demoOutput = Wout * demoStateWithBias;
%
% % 应用softmax
% expDemoOutput = exp(demoOutput - max(demoOutput));
% demoProbabilities = expDemoOutput ./ sum(expDemoOutput);
%
% % 显示结果
% [prob, idx] = max(demoProbabilities);
% fprintf('\n演示识别:\n');
% fprintf('真实标签: %s\n', testLabels(demoIdx));
% fprintf('预测标签: %s (置信度: %.2f%%)\n', uniqueLabels(idx), prob*100);
%
% % 绘制置信度分布
% figure;
% bar(1:numClasses, demoProbabilities);
% set(gca, 'XTick', 1:numClasses, 'XTickLabel', uniqueLabels);
% xlabel('类别');
% ylabel('置信度');
% title('语音识别置信度分布');
% grid on;

%% 辅助函数 - MFCC特征提取
% function mfccs = extractMFCC(audio, fs, frameLength, frameOverlap, numCoeffs)
% % 计算帧长和帧移（样本数）
% frameSampleLength = round(frameLength * fs);
% frameSampleOverlap = round(frameOverlap * fs);
%
% % 分帧
% frames = buffer(audio, frameSampleLength, frameSampleLength - frameSampleOverlap, 'nodelay');
%
% % 应用汉明窗
% hammingWindow = hamming(frameSampleLength);
% frames = frames .* hammingWindow;
%
% % 计算功率谱
% NFFT = 2^nextpow2(frameSampleLength);
% magFrames = abs(fft(frames, NFFT));
% powerFrames = (magFrames(1:NFFT/2+1, :)).^2;
%
% % 创建梅尔滤波器组
% nFilters = 40; % 梅尔滤波器数量
% lowFreq = 5;
% highFreq = fs/2;
% melFilters = melFilterBank(nFilters, NFFT, fs, lowFreq, highFreq);
%
% % 应用梅尔滤波器组
% melPower = melFilters * powerFrames;
%
% % 取对数
% logMelPower = log(melPower + eps);
%
% % 应用DCT获取MFCC系数
% mfccs = dct(logMelPower);
% mfccs = mfccs(2:numCoeffs+1, :); % 丢弃第0个系数，保留1到numCoeffs
%
% % 可选：应用倒谱提升
% % mfccs = lifter(mfccs, 22);
%
% mfccs = mfccs'; % 转置以便每行代表一帧
% end

% function filters = melFilterBank(nFilters, nfft, fs, lowFreq, highFreq)
% % 创建梅尔滤波器组
% lowMel = hz2mel(lowFreq);
% highMel = hz2mel(highFreq);
% melPoints = linspace(lowMel, highMel, nFilters+2);
% hzPoints = mel2hz(melPoints);
%
% % 转换为FFT bin索引
% bin = floor((nfft+1) * hzPoints / fs);
%
% % 创建滤波器组
% filters = zeros(nFilters, nfft/2+1);
% for j = 1:nFilters
%     for i = bin(j):bin(j+1)
%         filters(j, i) = (i - bin(j)) / (bin(j+1) - bin(j));
%     end
%     for i = bin(j+1):bin(j+2)
%         filters(j, i) = (bin(j+2) - i) / (bin(j+2) - bin(j+1));
%     end
% end
% end

% function mel = hz2mel(hz)
% % 将频率从Hz转换为梅尔刻度
% mel = 2595 * log10(1 + hz/700);
% end
%
% function hz = mel2hz(mel)
% % 将频率从梅尔刻度转换为Hz
% hz = 700 * (10.^(mel/2595) - 1);
% end

% function out = lifter(cepstra, L)
% % 应用倒谱提升
% if L > 0
%     [nframes, ncoeff] = size(cepstra);
%     n = 1:ncoeff;
%     lift = 1 + (L/2)*sin(pi*n/L);
%     out = diag(lift)*cepstra';
%     out = out';
% else
%     out = cepstra;
% end
% end

% %% 辅助函数 - ESN初始化
% function [Win, W] = initializeESN(inputSize, reservoirSize, spectralRadius, inputScaling, connectivity)
% % 初始化输入权重矩阵
% Win = (rand(reservoirSize, inputSize) * 2 - 1) * inputScaling;
%
% % 初始化储备池权重矩阵
% W = sprand(reservoirSize, reservoirSize, connectivity);
% W(W ~= 0) = W(W ~= 0) * 2 - 1;
%
% % 调整谱半径
% opts.disp = 0;
% rhoW = abs(eigs(W, 1, 'lm', opts));
% W = W * (spectralRadius / rhoW);
% end

% %% 辅助函数 - 收集储备池状态
% function states = collectReservoirStates(features, Win, W, leakingRate, reservoirSize)
% % 获取特征维度
% [numFeatures, seqLength, numSamples] = size(features);
% states = zeros(reservoirSize, numSamples);
%
% % 处理每个样本
% for sample = 1:numSamples
%     % 初始化储备池状态
%     x = zeros(reservoirSize, 1);
%
%     % 将序列输入储备池
%     for t = 1:seqLength
%         u = features(:, t, sample); % 当前时间步的输入
%         x = (1 - leakingRate) * x + leakingRate * tanh(Win * u + W * x);
%     end
%
%     % 存储最终状态
%     states(:, sample) = x;
% end
% end