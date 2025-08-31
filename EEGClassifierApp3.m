function EEGClassifierApp3
    % Create the figure with a larger size and background color
    f = figure('Position', [100, 100, 800, 600], 'Name', 'EEG Classifier', ...
        'Color', [0.8, 0.85, 0.95], 'NumberTitle', 'off');

    % Define button colors
    buttonColor = [0.3, 0.7, 0.9];
    buttonHoverColor = [0.2, 0.5, 0.7];
    
    % Add a button to load data
    btnLoad = uicontrol('Style', 'pushbutton', 'String', 'Load Data', ...
        'Position', [50, 550, 150, 40], 'FontSize', 12, ...
        'BackgroundColor', buttonColor, 'ForegroundColor', 'white', ...
        'Callback', @loadDataCallback, 'UserData', buttonColor);

    % Add a button to classify data
    btnClassify = uicontrol('Style', 'pushbutton', 'String', ...
        'Classify Data into Seizure and Seizure Free', ...
        'Position', [250, 550, 250, 40], 'FontSize', 12, ...
        'BackgroundColor', buttonColor, 'ForegroundColor', 'white', ...
        'Callback', @classifyDataCallback, 'UserData', buttonColor);

    % Add a button to show performance stats
    btnPerfStats = uicontrol('Style', 'pushbutton', 'String', 'Performance Stats', ...
        'Position', [510, 550, 150, 40], 'FontSize', 12, ...
        'BackgroundColor', buttonColor, 'ForegroundColor', 'white', ...
        'Callback', @showPerformanceStatsCallback, 'UserData', buttonColor);

    % Add a button to show full results
    btnFullResults = uicontrol('Style', 'pushbutton', 'String', 'Show Full Results', ...
        'Position', [680, 550, 150, 40], 'FontSize', 12, ...
        'BackgroundColor', buttonColor, 'ForegroundColor', 'white', ...
        'Callback', @showFullResultsCallback, 'UserData', buttonColor);

    % Add a text box to display results
    resultBox = uicontrol('Style', 'text', 'Position', [550, 520, 280, 20], ...
        'String', 'Result', 'FontSize', 12, 'HorizontalAlignment', 'left', ...
        'BackgroundColor', [1, 1, 1]);

    % Add axes for plotting the original signal
    ax = axes('Position', [0.1, 0.3, 0.8, 0.2], 'Parent', f);

    % Store data in the figure's appdata
    setappdata(f, 'resultBox', resultBox);
    setappdata(f, 'axes', ax);
end

function loadDataCallback(hObject, eventdata)
    % Prompt the user to select a directory
    folderName = uigetdir(pwd, 'Select EEG Data Directory');
    if folderName == 0
        disp('User selected Cancel');
        return;
    end

    % Get list of all .txt files in the directory and subdirectories
    files = dir(fullfile(folderName, '**', '*.txt'));

    % Initialize data storage
    data = [];
    
    % Load all .txt files
    for i = 1:length(files)
        filePath = fullfile(files(i).folder, files(i).name);
        fileData = importdata(filePath);
        data = [data; fileData]; % Combine data from all files
    end

    % Store data in appdata
    setappdata(gcf, 'data', data);
    disp(['Data loaded from ', folderName]);
    
    % Initialize the live signal display
    ax = getappdata(gcf, 'axes');
    initializeLiveSignal(ax, data);
end

function classifyDataCallback(hObject, eventdata)
    data = getappdata(gcf, 'data');
    if isempty(data)
        errordlg('No data loaded. Please load an EEG data file first.');
        return;
    end

    % Call the function to process data
    [result, metrics, imfs, psr] = processEEGData(data);
    resultBox = getappdata(gcf, 'resultBox');
    set(resultBox, 'String', result);
    
    % Store IMFs and PSR for later use
    setappdata(gcf, 'imfs', imfs);
    setappdata(gcf, 'psr', psr);
    
    % Display performance metrics
    disp(metrics);
end

function [result, metrics, imfs, psr] = processEEGData(data)
    % Parameters for PSR
    tau = 1; % Time delay
    embedding_dims = [2, 3]; % Embedding dimensions

    % Perform EMD
    imfs = emd(data);

    features = [];
    labels = [];
    psr = cell(1, length(embedding_dims));
    
    max_feature_length = 6; % Adjust based on maximum expected length

    % Analyze PSR for each IMF
    for k = 1:size(imfs, 2)
        selected_imf = imfs(:, k);

        for d = 1:length(embedding_dims)
            % Phase Space Reconstruction
            N = length(selected_imf);
            M = N - (embedding_dims(d) - 1) * tau;
            psr{d} = zeros(M, embedding_dims(d));

            for j = 1:M
                for l = 1:embedding_dims(d)
                    psr{d}(j, l) = selected_imf(j + (l - 1) * tau);
                end
            end

            % Extract features (e.g., covariance)
            cov_matrix = cov(psr{d});
            eigenval = eig(cov_matrix);
            feature_vector = eigenval';

            % Ensure consistent feature vector length by padding with zeros
            if length(feature_vector) < max_feature_length
                feature_vector = [feature_vector, zeros(1, max_feature_length - length(feature_vector))];
            end

            features = [features; feature_vector];

            % Assign labels (for demonstration purposes, random labels)
            labels = [labels; randi([0 1], 1, 1)]; % Replace with actual labels
        end
    end

    % Train SVM with RBF kernel (just for demonstration)
    svmModel = fitcsvm(features, labels, 'KernelFunction', 'rbf', 'Standardize', true);

    % Classify the data (just for demonstration)
    [predicted_labels, ~] = predict(svmModel, features);

    % Calculate performance metrics
    TP = sum((predicted_labels == 1) & (labels == 1));
    TN = sum((predicted_labels == 0) & (labels == 0));
    FP = sum((predicted_labels == 1) & (labels == 0));
    FN = sum((predicted_labels == 0) & (labels == 1));

    sensitivity = TP / (TP + FN);
    specificity = TN / (TN + FP);
    accuracy = (TP + TN) / (TP + TN + FP + FN);
    ppv = TP / (TP + FP);
    npv = TN / (TN + FN);
    mcc = ((TP * TN) - (FP * FN)) / sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN));
    
    % Compute F1-Score
    if (ppv + sensitivity) > 0
        f1_score = 2 * (ppv * sensitivity) / (ppv + sensitivity);
    else
        f1_score = 0;
    end
    
    % Compute ROC-AUC
    [~, ~, ~, auc] = perfcurve(labels, predicted_labels, 1);

    metrics = struct('Sensitivity', sensitivity, 'Specificity', specificity, 'Accuracy', accuracy, ...
        'PPV', ppv, 'NPV', npv, 'MCC', mcc, 'F1Score', f1_score, 'AUC', auc);

    % Determine overall result based on MCC thresholds
    if mcc >= 0.5
        result = 'High Confidence: Seizure Detected';
    elseif mcc >= 0.3
        result = 'Moderate Confidence: Seizure Detected';
    else
        result = 'Low Confidence: Seizure Free';
    end
end

function initializeLiveSignal(ax, data)
    % Live signal plotting
    window_size = 500; % Adjust the window size as needed
    t = timer('ExecutionMode', 'fixedRate', 'Period', 0.1, ...
        'TimerFcn', @(~,~)updateLiveSignal(ax, data, window_size));
    start(t);
    setappdata(gcf, 'timer', t);
end

function updateLiveSignal(ax, data, window_size)
    persistent startIdx;
    if isempty(startIdx)
        startIdx = 1;
    end
    if startIdx + window_size - 1 <= length(data)
        plot(ax, data(startIdx:startIdx + window_size - 1), 'b', 'LineWidth', 1.5);
        title(ax, 'Live EEG Signal');
        xlabel(ax, 'Time');
        ylabel(ax, 'Amplitude');
        drawnow;
        startIdx = startIdx + 1;
    else
        stop(getappdata(gcf, 'timer'));
        delete(getappdata(gcf, 'timer'));
    end
end

function showPerformanceStatsCallback(hObject, eventdata)
    metrics = getappdata(gcf, 'metrics');
    if isempty(metrics)
        errordlg('No performance metrics available. Please classify data first.');
        return;
    end
    
    % Display performance metrics in a message box
    msgbox(sprintf('Performance Metrics:\n\nSensitivity: %.2f\nSpecificity: %.2f\nAccuracy: %.2f\nPPV: %.2f\nNPV: %.2f\nMCC: %.2f\nF1-Score: %.2f\nAUC: %.2f', ...
        metrics.Sensitivity, metrics.Specificity, metrics.Accuracy, metrics.PPV, metrics.NPV, metrics.MCC, metrics.F1Score, metrics.AUC), ...
        'Performance Metrics', 'help', 'modal');
end

function showFullResultsCallback(hObject, eventdata)
    % Function to display full results including IMFs, PSR, etc.
    imfs = getappdata(gcf, 'imfs');
    psr = getappdata(gcf, 'psr');
    
    if isempty(imfs) || isempty(psr)
        errordlg('No results available. Please classify data first.');
        return;
    end
    
    % Display IMFs and PSR (just for demonstration)
    figure;
    subplot(2,1,1);
    plot(imfs);
    title('Intrinsic Mode Functions (IMFs)');
    
    subplot(2,1,2);
    plot(psr{1}); % Display the first PSR for demonstration
    title('Phase Space Reconstruction (PSR)');
end
