% Reproduce the partitions with the same MATLAB setup and use the
% component threshold documented in the course presentation.
rng(42, "twister");
threshold = 0.80;
numRepeatsForTiming = 50;

load fisheriris

X = meas;
y = categorical(species);

cvHoldout = cvpartition(y, "HoldOut", 0.15);

idxTrain = training(cvHoldout);
idxTest = test(cvHoldout);

XTrain = X(idxTrain, :);
yTrain = y(idxTrain);

XTest = X(idxTest, :);
yTest = y(idxTest);

nTrain = size(XTrain, 1);
kCenter = round(sqrt(nTrain));
kMax = kCenter + 10;

kList = 1:kMax;

cv9 = cvpartition(yTrain, "KFold", 9);

methods = ["KNN", "PCA_KNN", "SVD_KNN"];

results = table;
allConfusionMatrices = struct;

for m = 1:3
    methodName = methods(m);

    [bestK, cvAccuracy, cvDetails] = selectBestK(XTrain, yTrain, methodName, kList, threshold, cv9);

    [XTrainReduced, XTestReduced, numFeatures, ratio, cumulativeRatio, values] = transformFeatures(XTrain, XTest, methodName, threshold);


    if size(XTrainReduced,2) >= 2

        figure;
        hold on;

        classOrder = categories(yTrain);
        colors = lines(numel(classOrder));

        for c = 1:numel(classOrder)

            idx = yTrain == classOrder{c};

            scatter( XTrainReduced(idx,1),XTrainReduced(idx,2),70,colors(c,:),'filled');

        end

        grid on;
        legend(classOrder,'Location','best');

        switch methodName

            case "PCA_KNN"
                xlabel('PC-1');
                ylabel('PC-2');

            case "SVD_KNN"
                xlabel('SVD Component 1');
                ylabel('SVD Component 2');

        end

        title("Training Set Visualization - " + methodName);

        hold off;

    end

    trainTime = measureTrainingTime(XTrainReduced, yTrain, bestK, numRepeatsForTiming);

    finalModel = fitcknn(XTrainReduced, yTrain,"NumNeighbors", bestK,"Distance", "euclidean","Standardize", false,"BreakTies", "nearest");

    yPred = predict(finalModel, XTestReduced);

    testAccuracy = mean(yPred == yTest);

    classOrder = categories(y);
    C = confusionmat(yTest, yPred, "Order", categorical(classOrder));

    figure;
    confusionchart(C, classOrder);
    title("Confusion Matrix - " + methodName);

    allConfusionMatrices.(char(methodName)) = C;

    newRow = table(methodName,numFeatures,bestK,cvAccuracy,testAccuracy,trainTime, ...
        'VariableNames', {'Method', 'NumFeaturesAfterReduction', 'BestK','CVAccuracy', 'TestAccuracy', 'TrainTimeSeconds'});

    results = [results; newRow];

    disp("CV details for method: " + methodName);
    disp(cvDetails);

    if methodName == "PCA_KNN" || methodName == "SVD_KNN"
        plotScree(ratio, cumulativeRatio, methodName, threshold);
    end
end

disp("Final Comparison Table:");
disp(results);

disp("Confusion Matrices:");
disp(allConfusionMatrices);


function [bestK, bestAccuracy, cvDetails] = selectBestK(XTrain, yTrain, methodName, kList, threshold, cv9)

    meanAccuracies = zeros(numel(kList), 1);

    for i = 1:numel(kList)
        k = kList(i);
        foldAccuracies = zeros(cv9.NumTestSets, 1);

        for fold = 1:9
            idxTr = training(cv9, fold);
            idxVal = test(cv9, fold);

            XFoldTrain = XTrain(idxTr, :);
            yFoldTrain = yTrain(idxTr);

            XFoldVal = XTrain(idxVal, :);
            yFoldVal = yTrain(idxVal);

            [XFoldTrainReduced, XFoldValReduced, ~] = transformFeatures(XFoldTrain, XFoldVal, methodName, threshold);

            model = fitcknn(XFoldTrainReduced, yFoldTrain,"NumNeighbors", k,"Distance", "euclidean","Standardize", false,"BreakTies", "nearest");

            yValPred = predict(model, XFoldValReduced);

            foldAccuracies(fold) = mean(yValPred == yFoldVal);
        end

        meanAccuracies(i) = mean(foldAccuracies);
    end

    bestAccuracy = max(meanAccuracies);
    bestCandidates = find(meanAccuracies == bestAccuracy);
    bestIndex = bestCandidates(1);

    bestK = kList(bestIndex);

    cvDetails = table(kList(:), meanAccuracies,'VariableNames', {'K', 'MeanCVAccuracy'});
end


function [XTrainOut, XTestOut, numFeatures, ratio, cumulativeRatio, values] = transformFeatures(XTrain, XTest, methodName, threshold)

    mu = mean(XTrain, 1);
    sigma = std(XTrain, 0, 1);
    sigma(sigma == 0) = 1;
    XTrainZ = (XTrain - mu) ./ sigma;
    XTestZ = (XTest - mu) ./ sigma;

    ratio = [];
    cumulativeRatio = [];
    values = [];
    numFeatures = size(XTrainZ, 2);

    switch methodName
        case "KNN"
            XTrainOut = XTrainZ;
            XTestOut = XTestZ;

        case "PCA_KNN"
            [coeff, score, latent, ~, explained, muPCA] = pca(XTrainZ);

            ratio = explained / 100;
            cumulativeRatio = cumsum(ratio);

            numComponents = find(cumulativeRatio >= threshold, 1, 'first');

            XTrainOut = score(:, 1:numComponents);
            XTestOut = (XTestZ - muPCA) * coeff(:, 1:numComponents);

            numFeatures = numComponents;
            values = latent;


        case "SVD_KNN"
            centerSVD = mean(XTrainZ, 1);
            XTrainCentered = XTrainZ - centerSVD;
            XTestCentered = XTestZ - centerSVD;

            [~, S, V] = svd(XTrainCentered, "econ");

            singularValues = diag(S);
            ratio = singularValues / sum(singularValues);
            cumulativeRatio = cumsum(ratio);

            numComponents = find(cumulativeRatio >= threshold, 1, "first");

            XTrainOut = XTrainCentered * V(:, 1:numComponents);
            XTestOut = XTestCentered * V(:, 1:numComponents);

            numFeatures = numComponents;
            values = singularValues;

        otherwise
            error("Unknown method name.");
    end
end


function avgTime = measureTrainingTime(XTrain, yTrain, k, numRepeats)

    tic;
    for r = 1:numRepeats
        fitcknn(XTrain, yTrain,"NumNeighbors", k,"Distance", "euclidean","Standardize", false,"BreakTies", "nearest");
    end
    avgTime = toc / numRepeats;
end


function plotScree(ratio, cumulativeRatio, methodName, threshold)

    figure;
    bar(ratio);
    hold on;
    plot(cumulativeRatio, "-o", "LineWidth", 1.5);
    yline(threshold, "--", sprintf("Threshold = %.2f", threshold));
    grid on;

    xlabel("Component Index");
    ylabel("Normalized Value / Cumulative Value");
    title("Scree Plot - " + methodName, 'Interpreter', 'none');

    legend("Normalized values", "Cumulative values", "Threshold", "Location", "best");
end