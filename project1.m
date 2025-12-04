cd /Users/awnnesha/Documents/MATLAB

pwd

dir


dataDir = fullfile(pwd, 'waste_dataset');

imds = imageDatastore(dataDir, ...
    'IncludeSubfolders', true, ...
    'LabelSource', 'foldernames');

tbl = countEachLabel(imds)


[imdsTrain, imdsVal] = splitEachLabel(imds, 0.8, 'randomized');

net = mobilenetv2;

inputSize = net.Layers(1).InputSize;  

augTrain = augmentedImageDatastore(inputSize(1:2), imdsTrain, ...
    'ColorPreprocessing', 'gray2rgb');

augVal = augmentedImageDatastore(inputSize(1:2), imdsVal, ...
    'ColorPreprocessing', 'gray2rgb');

lgraph = layerGraph(net);

numClasses = numel(categories(imdsTrain.Labels)); 

newLearnableLayer = convolution2dLayer(1, numClasses, ...
    'Name', 'new_conv', ...
    'WeightLearnRateFactor', 10, ...
    'BiasLearnRateFactor', 10);

lgraph = replaceLayer(lgraph, 'Logits', newLearnableLayer);

newClassLayer = classificationLayer('Name', 'new_classoutput');
lgraph = replaceLayer(lgraph, 'ClassificationLayer_Logits', newClassLayer);

miniBatchSize = 16;
valFrequency  = max(floor(numel(imdsTrain.Files) / miniBatchSize), 1);

options = trainingOptions('adam', ...
    'MiniBatchSize', miniBatchSize, ...
    'MaxEpochs', 8, ...
    'InitialLearnRate', 1e-4, ...
    'Shuffle', 'every-epoch', ...
    'ValidationData', augVal, ...
    'ValidationFrequency', valFrequency, ...
    'Verbose', true, ...
    'Plots', 'training-progress');

trainedNet = trainNetwork(augTrain, lgraph, options);

[YPred, scores] = classify(trainedNet, augVal);
YTrue = imdsVal.Labels;

accuracy = mean(YPred == YTrue)

figure;
confusionchart(YTrue, YPred);
title('Plastic vs Metal vs Paper/Cardboard vs Glass');


cam = webcam;   % open default camera

inputSize = trainedNet.Layers(1).InputSize;

for k = 1:10   % capture 10 frames 
    img = snapshot(cam);
    imgResized = imresize(img, inputSize(1:2));

    [label, ~] = classify(trainedNet, imgResized);

    imshow(img);
    title("Predicted: " + string(label));
    drawnow;
end

clear cam;     % release camera