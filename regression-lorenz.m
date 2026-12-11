clear
clc

% n = randi([1,1e4])
% rng(3375)

%% generate training data
y0 = rand(3,1);
tspan = [0,500];
[t1,data] = rk4(@lorenz,tspan,y0,50000);
Data = data(5001:end,:)';
% [Data,PS] = mapstd(Data,0,1);
[Data,PS] = mapminmax(Data,0,1);

%% building RC
%% biological Wres
% % read data
% DMN = load('../points_400/DMN.txt');
% DA = load('../points_400/DA.txt');
% CONT = load('../points_400/CONT.txt');
% LIM = load('../points_400/LIM.txt');
% SM = load('../points_400/SM.txt');
% VA = load('../points_400/VA.txt');
% VIS = load('../points_400/VIS.txt');
%
% % read human brain data
% filePaths = cellfun(@(x) sprintf('../points_400/Whole_Brain_Label_Connectome%02d.csv', x), num2cell(1:100), 'UniformOutput', false);
%
% % consensus matrix
% W = generate_consensus('../points_400/Whole_Brain_Label_Connectome1.csv', filePaths{:});
%
% % normalization
% min_value = min(W(:));
% max_value = max(W(:));
% W = (W - min_value) / (max_value - min_value);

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

% repeat simulations
sr = 0.2:0.2:10;
% sr = 1;%1/8
number_bio = zeros(50,length(sr));
pl_bio = zeros(50,length(sr));
number_ran1 = zeros(50,length(sr));
pl_ran1 = zeros(50,length(sr));
number_ran2 = zeros(50,length(sr));
pl_ran2 = zeros(50,length(sr));
number_ran3 = zeros(50,length(sr));
pl_ran3 = zeros(50,length(sr));

for ii = 1:length(sr)
    pbj = sr(ii);
    for jj = 1:50
        % the same sp
        W = W .* ( pbj /max(abs(eig(W))));
        % shuffled_W = shuffled_W .* ( pbj /max(abs(eig(shuffled_W))));
        for i = 1:3
            shuffled_W = shuffled(:,(i-1)*n11+1:i*n11);
            shuffled_W = shuffled_W .* ( pbj /max(abs(eig(shuffled_W))));
            shuffled(:,(i-1)*n11+1:i*n11) = shuffled_W;
        end
        %% other parameter
        inSize = size(Data,1);
        outSize = size(Data,1);
        resSize = size(W,1);
        a = 0.9;
        IS = 4;
        Win = IS*(rand(resSize,1+inSize)-0.5);

        trainLen = 6000;
        testLen = 3000;
        initLen = 500;

        %% bio-rc
        X = zeros(1+inSize+resSize,trainLen);
        Y_m = Data(:,initLen+1:initLen+trainLen);
        r = zeros(resSize,1);
        inputvalue = zeros(resSize,trainLen);
        for t = 1:trainLen+initLen-1
            u = Data(:,t);
            r = (1-a)*r + a*tanh( Win*[1;u] + W*r );
            if t > initLen-1
                X(:,t-initLen+1) = [1;u;r];
                % inputvalue(:,t-initLen+1) = Win*[1;u] + W*r;
            end
        end

        % %%figure
        % x = reshape(inputvalue,[1,size(inputvalue,1)*trainLen]);
        % figure
        % histogram(x,50)
        % figure
        % plot(x,tanh(x),'.')

        reg = 1e-8;
        Wout = ((X*X' + reg*eye(1+inSize+resSize)) \ (X*Y_m'))';

        %% ran-rc1
        shuffled_W = shuffled(:,1:n11);
        X = zeros(1+inSize+resSize,trainLen);
        Y_m = Data(:,initLen+1:initLen+trainLen);
        r = zeros(resSize,1);
        inputvalue = zeros(resSize,trainLen);
        for t = 1:trainLen+initLen-1
            u = Data(:,t);
            r = (1-a)*r + a*tanh( Win*[1;u] + shuffled_W*r );
            if t > initLen-1
                 X(:,t-initLen+1) = [1;u;r];
                % inputvalue(:,t-initLen+1) = Win*[1;u] + shuffled_W*r;
            end
        end

        % %% figure
        % x = reshape(inputvalue,[1,size(inputvalue,1)*trainLen]);
        % figure
        % histogram(x,50)
        % figure
        % plot(x,tanh(x),'.')

        % reg = 1e-8;
        Wout_ran1 = ((X*X' + reg*eye(1+inSize+resSize)) \ (X*Y_m'))';

        %% ran-rc2
        shuffled_W = shuffled(:,n11+1:2*n11);
        X = zeros(1+inSize+resSize,trainLen);
        Y_m = Data(:,initLen+1:initLen+trainLen);
        r = zeros(resSize,1);
        for t = 1:trainLen+initLen-1
            u = Data(:,t);
            r = (1-a)*r + a*tanh( Win*[1;u] + shuffled_W*r );
            if t > initLen-1
                X(:,t-initLen+1) = [1;u;r];
            end
        end

        % reg = 1e-8;
        Wout_ran2 = ((X*X' + reg*eye(1+inSize+resSize)) \ (X*Y_m'))';

        %% ran-rc3
        shuffled_W = shuffled(:,2*n11+1:3*n11);
        X = zeros(1+inSize+resSize,trainLen);
        Y_m = Data(:,initLen+1:initLen+trainLen);
        r = zeros(resSize,1);
        for t = 1:trainLen+initLen-1
            u = Data(:,t);
            r = (1-a)*r + a*tanh( Win*[1;u] + shuffled_W*r );
            if t > initLen-1
                X(:,t-initLen+1) = [1;u;r];
            end
        end

        % reg = 1e-8;
        Wout_ran3 = ((X*X' + reg*eye(1+inSize+resSize)) \ (X*Y_m'))';

        % test
        count_in_range = zeros(1,20);
        S = zeros(1,20);
        count_in_range_ran1 = zeros(1,20);
        S_ran1 = zeros(1,20);
        count_in_range_ran2 = zeros(1,20);
        S_ran2 = zeros(1,20);
        count_in_range_ran3 = zeros(1,20);
        S_ran3 = zeros(1,20);
        for kk = 1:20
            teststart = randi([15000,40000]);
            %% bio-rc
            test = zeros(outSize,testLen);
            input_val = zeros(resSize,testLen);
            output_val = zeros(resSize,testLen);
            r = zeros(resSize,1);
            for t = 1:initLen
                u = Data(:,t+teststart-1);
                r = (1-a)*r + a*tanh( Win*[1;u] + W*r );
            end
            u = Wout*[1;u;r];
            for t = 1:testLen
                r = (1-a)*r + a*tanh( Win*[1;u] + W*r );
                input_val(:,t) = Win*[1;u] + W*r;
                output_val(:,t) = tanh( Win*[1;u] + W*r );
                u = Wout*[1;u;r];
                test(:,t) = u;
            end
            output_range = [-0.9, 0.9];
            count_in_range(kk) = sum(output_val(:) >= output_range(1) & output_val(:) <= output_range(2))/testLen;
            % number_bio(kk+(jj-1)*10,ii) = sum(output_val(:) >= output_range(1) & output_val(:) <= output_range(2));

            testdata = Data(:,teststart+initLen+1:teststart+initLen+testLen);

            % x = reshape(input_val,[1,size(inputvalue,1)*testLen]);
            % figure
            % histogram(x,100)
            % figure
            % plot(x,tanh(x),'.')
            % 
            % figure
            % subplot(3,1,1)
            % plot(testdata(1,:),'linewidth',1.5)
            % hold on
            % plot(test(1,:),'linewidth',1.5)
            % subplot(3,1,2)
            % plot(testdata(2,:),'linewidth',1.5)
            % hold on
            % plot(test(2,:),'linewidth',1.5)
            % subplot(3,1,3)
            % plot(testdata(3,:),'linewidth',1.5)
            % hold on
            % plot(test(3,:),'linewidth',1.5)

            error = abs(testdata-test);
            A = find(error(1,:)>0.3,1,'first');
            B = find(error(2,:)>0.3,1,'first');
            C = find(error(3,:)>0.3,1,'first');
            if isempty(A)==1%a为空返回1；a非空返回0。
                A=testLen;
            end
            if isempty(B)==1
                B=testLen;
            end
            if isempty(C)==1
                C=testLen;
            end
            S(kk) = min([A,B,C])*0.01*0.906;
            % pl_bio(kk+(jj-1)*10,ii) = min([A,B,C])*0.01*0.906;

            %% ran-rc1
            shuffled_W = shuffled(:,1:n11);
            test_ran1 = zeros(outSize,testLen);
            % input_val = zeros(resSize,testLen);
            output_val = zeros(resSize,testLen);
            r = zeros(resSize,1);
            for t = 1:initLen
                u = Data(:,t+teststart-1);
                r = (1-a)*r + a*tanh( Win*[1;u] + shuffled_W*r );
            end
            u = Wout_ran1*[1;u;r];
            for t = 1:testLen
                r = (1-a)*r + a*tanh( Win*[1;u] + shuffled_W*r );
                input_val(:,t) = Win*[1;u] + shuffled_W*r;
                output_val(:,t) = tanh( Win*[1;u] + shuffled_W*r );
                u = Wout_ran1*[1;u;r];
                test_ran1(:,t) = u;
            end
            % output_range = [-0.9, 0.9];
            count_in_range_ran1(kk) = sum(output_val(:) >= output_range(1) & output_val(:) <= output_range(2))/testLen;
            % number_ran1(kk+(jj-1)*10,ii) = sum(output_val(:) >= output_range(1) & output_val(:) <= output_range(2));

            % testdata = Data(:,teststart+initLen+1:teststart+initLen+testLen);

            % x = reshape(input_val,[1,size(inputvalue,1)*testLen]);
            % figure
            % histogram(x,100)
            % figure
            % plot(x,tanh(x),'.')
            % 
            % figure
            % subplot(3,1,1)
            % plot(testdata(1,:),'linewidth',1.5)
            % hold on
            % plot(test_ran1(1,:),'linewidth',1.5)
            % subplot(3,1,2)
            % plot(testdata(2,:),'linewidth',1.5)
            % hold on
            % plot(test_ran1(2,:),'linewidth',1.5)
            % subplot(3,1,3)
            % plot(testdata(3,:),'linewidth',1.5)
            % hold on
            % plot(test_ran1(3,:),'linewidth',1.5)

            error_ran1 = abs(testdata-test_ran1);
            A = find(error_ran1(1,:)>0.3,1,'first');
            B = find(error_ran1(2,:)>0.3,1,'first');
            C = find(error_ran1(3,:)>0.3,1,'first');
            if isempty(A)==1%a为空返回1；a非空返回0。
                A=testLen;
            end
            if isempty(B)==1
                B=testLen;
            end
            if isempty(C)==1
                C=testLen;
            end
            S_ran1(kk) = min([A,B,C])*0.01*0.906;
            % pl_ran1(kk+(jj-1)*10,ii) = min([A,B,C])*0.01*0.906;

            %% ran-rc2
            shuffled_W = shuffled(:,n11+1:2*n11);
            test_ran2 = zeros(outSize,testLen);
            % input_val = zeros(resSize,testLen);
            output_val = zeros(resSize,testLen);
            r = zeros(resSize,1);
            for t = 1:initLen
                u = Data(:,t+teststart-1);
                r = (1-a)*r + a*tanh( Win*[1;u] + shuffled_W*r );
            end
            u = Wout_ran2*[1;u;r];
            for t = 1:testLen
                r = (1-a)*r + a*tanh( Win*[1;u] + shuffled_W*r );
                % input_val(:,t) = Win*[1;u] + shuffled_W*r;
                output_val(:,t) = tanh( Win*[1;u] + shuffled_W*r );
                u = Wout_ran2*[1;u;r];
                test_ran2(:,t) = u;
            end
            % output_range = [-0.9, 0.9];
            count_in_range_ran2(kk) = sum(output_val(:) >= output_range(1) & output_val(:) <= output_range(2))/testLen;
            % number_ran2(kk+(jj-1)*10,ii) = sum(output_val(:) >= output_range(1) & output_val(:) <= output_range(2));

            % testdata = Data(:,teststart+initLen+1:teststart+initLen+testLen);

            % figure
            % subplot(3,1,1)
            % plot(testdata(1,:),'linewidth',1.5)
            % hold on
            % plot(test(1,:),'linewidth',1.5)
            % subplot(3,1,2)
            % plot(testdata(2,:),'linewidth',1.5)
            % hold on
            % plot(test(2,:),'linewidth',1.5)
            % subplot(3,1,3)
            % plot(testdata(3,:),'linewidth',1.5)
            % hold on
            % plot(test(3,:),'linewidth',1.5)

            error_ran2 = abs(testdata-test_ran2);
            A = find(error_ran2(1,:)>0.3,1,'first');
            B = find(error_ran2(2,:)>0.3,1,'first');
            C = find(error_ran2(3,:)>0.3,1,'first');
            if isempty(A)==1%a为空返回1；a非空返回0。
                A=testLen;
            end
            if isempty(B)==1
                B=testLen;
            end
            if isempty(C)==1
                C=testLen;
            end
            S_ran2(kk) = min([A,B,C])*0.01*0.906;
            % pl_ran2(kk+(jj-1)*10,ii) = min([A,B,C])*0.01*0.906;

            %% ran-rc3
            shuffled_W = shuffled(:,2*n11+1:3*n11);
            test_ran3 = zeros(outSize,testLen);
            % input_val = zeros(resSize,testLen);
            output_val = zeros(resSize,testLen);
            r = zeros(resSize,1);
            for t = 1:initLen
                u = Data(:,t+teststart-1);
                r = (1-a)*r + a*tanh( Win*[1;u] + shuffled_W*r );
            end
            u = Wout_ran3*[1;u;r];
            for t = 1:testLen
                r = (1-a)*r + a*tanh( Win*[1;u] + shuffled_W*r );
                % input_val(:,t) = Win*[1;u] + shuffled_W*r;
                output_val(:,t) = tanh( Win*[1;u] + shuffled_W*r );
                u = Wout_ran3*[1;u;r];
                test_ran3(:,t) = u;
            end
            % output_range = [-0.9, 0.9];
            count_in_range_ran3(kk) = sum(output_val(:) >= output_range(1) & output_val(:) <= output_range(2))/testLen;
            % number_ran3(kk+(jj-1)*10,ii) = sum(output_val(:) >= output_range(1) & output_val(:) <= output_range(2));

            % testdata = Data(:,teststart+initLen+1:teststart+initLen+testLen);

            % figure
            % subplot(3,1,1)
            % plot(testdata(1,:),'linewidth',1.5)
            % hold on
            % plot(test(1,:),'linewidth',1.5)
            % subplot(3,1,2)
            % plot(testdata(2,:),'linewidth',1.5)
            % hold on
            % plot(test(2,:),'linewidth',1.5)
            % subplot(3,1,3)
            % plot(testdata(3,:),'linewidth',1.5)
            % hold on
            % plot(test(3,:),'linewidth',1.5)

            error_ran3 = abs(testdata-test_ran3);
            A = find(error_ran3(1,:)>0.3,1,'first');
            B = find(error_ran3(2,:)>0.3,1,'first');
            C = find(error_ran3(3,:)>0.3,1,'first');
            if isempty(A)==1%a为空返回1；a非空返回0。
                A=testLen;
            end
            if isempty(B)==1
                B=testLen;
            end
            if isempty(C)==1
                C=testLen;
            end
            S_ran3(kk) = min([A,B,C])*0.01*0.906;
            % pl_ran3(kk+(jj-1)*10,ii) = min([A,B,C])*0.01*0.906;
        end
        number_bio(jj,ii) = mean(count_in_range);
        pl_bio(jj,ii) = mean(S);
        number_ran1(jj,ii) = mean(count_in_range_ran1);
        pl_ran1(jj,ii) = mean(S_ran1);
        number_ran2(jj,ii) = mean(count_in_range_ran2);
        pl_ran2(jj,ii) = mean(S_ran2);
        number_ran3(jj,ii) = mean(count_in_range_ran3);
        pl_ran3(jj,ii) = mean(S_ran3);
    end
end

% save('Bio_count_in_range.mat','number_bio')
% save('Ran_count_in_range.mat','number_ran1')
% save('Ran1_count_in_range.mat','number_ran2')
% save('Ran2_count_in_range.mat','number_ran3')
% 
% save('Bio_median_time_point.mat','pl_bio')
% save('Ran_median_time_point.mat.mat','pl_ran1')
% save('Ran1_median_time_point.mat.mat','pl_ran2')
% save('Ran2_median_time_point.mat.mat','pl_ran3')

%% figure
r_values = sr;
figure
boxplot(number_bio, 'Widths', 0.3, 'Symbol', 'o', 'OutlierSize', 5, 'color', [66 / 255, 188 / 255, 255 / 255]);
hold on;
boxplot(number_ran1, 'Widths', 0.3, 'Symbol', 's', 'OutlierSize', 5, 'color', [200 / 255, 53 / 255, 254/ 255]);
hold on;
boxplot(number_ran2, 'Widths', 0.3, 'Symbol', 's', 'OutlierSize', 5, 'color', [1, 0.7, 0]);
hold on;
boxplot(number_ran3, 'Widths', 0.3, 'Symbol', 's', 'OutlierSize', 5, 'color', [0, 0.8, 0.6]);
hold on;
plot(mean(number_bio));
hold on;
plot(mean([number_ran1;number_ran2;number_ran3]));
hold on;
h1 = plot(nan, nan, 'o', 'MarkerSize', 8, 'Color', [66 / 255, 188 / 255, 255 / 255]);
h2 = plot(nan, nan, 's', 'MarkerSize', 8, 'Color', [200 / 255, 53 / 255, 254/ 255]);
h3 = plot(nan, nan, 's', 'MarkerSize', 8, 'Color', [1, 0.7, 0]);
h4 = plot(nan, nan, 's', 'MarkerSize', 8, 'Color', [0, 0.8, 0.6]);
legend([h1, h2, h3, h4], {'BioRC', 'RanRC1', 'RanRC2', 'RanRC3'});
xticks(1:25:numel(r_values));
% xticklabels([0.2:0.4:pbj]);
xlabel('r values');
ylabel('number of points');
set(gca, 'YScale', 'log');
set(gcf, 'Position', [100, 100, 800, 400]);
hold off;

figure
boxplot(pl_bio, 'Widths', 0.3, 'Symbol', 'o', 'OutlierSize', 5, 'color', [66 / 255, 188 / 255, 255 / 255]);
hold on;
boxplot(pl_ran1, 'Widths', 0.3, 'Symbol', 's', 'OutlierSize', 5, 'color', [200 / 255, 53 / 255, 254/ 255]);
hold on;
boxplot(pl_ran2, 'Widths', 0.3, 'Symbol', 's', 'OutlierSize', 5, 'color', [1, 0.7, 0]);
hold on;
boxplot(pl_ran3, 'Widths', 0.3, 'Symbol', 's', 'OutlierSize', 5, 'color', [0, 0.8, 0.6]);
hold on;
plot(mean(pl_bio));
hold on;
plot(mean([pl_ran1;pl_ran2;pl_ran3]));
hold on;
h1 = plot(nan, nan, 'o', 'MarkerSize', 8, 'Color', [66 / 255, 188 / 255, 255 / 255]);
h2 = plot(nan, nan, 's', 'MarkerSize', 8, 'Color', [200 / 255, 53 / 255, 254/ 255]);
h3 = plot(nan, nan, 's', 'MarkerSize', 8, 'Color', [1, 0.7, 0]);
h4 = plot(nan, nan, 's', 'MarkerSize', 8, 'Color', [0, 0.8, 0.6]);
legend([h1, h2, h3, h4], {'BioRC', 'RanRC1', 'RanRC2', 'RanRC3'});
xlabel('r values');
ylabel('predictive validity');
xticks(1:25:numel(r_values));
% xticklabels([0.2:0.4:pbj]);
% ylim([200, 1400]);
set(gcf, 'Position', [100, 100, 800, 400]);
hold off;


%% functions
%lorenz function and RK4
function [t,y]=rk4(f,tspan,y0,n)
h=(tspan(2)-tspan(1))/n;
t=tspan(1):h:tspan(2);
y=zeros(length(y0),length(t));
y(:,1)=y0;
for m=2:length(t)
    k1=f(t(m-1),y(:,m-1));
    k2=f(t(m-1)+h/2,y(:,m-1)+k1*h/2);
    k3=f(t(m-1)+h/2,y(:,m-1)+k2*h/2);
    k4=f(t(m-1)+h,y(:,m-1)+k3*h);
    y(:,m)=y(:,m-1)+(k1+2*k2+2*k3+k4)*h/6;
end
t=t';
y=y';
end

function dy_dt=lorenz(t,y)
p=10;
r=28;
b=8/3;
dx_dt=p*(y(2)-y(1));
dy_dt=r*y(1)-y(2)-y(1)*y(3);
dz_dt=y(1)*y(2)-b*y(3);
dy_dt=[dx_dt;dy_dt;dz_dt];
end