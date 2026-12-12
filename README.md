# Iris Classification with KNN and Dimensionality Reduction in MATLAB

How does reducing four Iris measurements to two components affect k-nearest neighbors (KNN)? This project compares KNN on all four standardized features with KNN after PCA and after an explicit SVD projection. It uses MATLAB's built-in Fisher Iris dataset, which contains 150 specimens from three species.

## Results from the original MATLAB run

| Input to KNN | Dimensions | Selected k | Mean 9-fold CV accuracy | Holdout accuracy | Correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standardized features | 4 | 8 | 96.83% | 95.45% | 21/22 |
| PCA projection | 2 | 17 | 92.12% | 90.91% | 20/22 |
| SVD projection | 2 | 17 | 92.12% | 90.91% | 20/22 |

In this split, the four-feature baseline correctly classified one more test specimen than either reduced representation. Both reduced runs gave identical confusion matrices. All errors involved *versicolor* and *virginica*. The table records a single course-presentation run at a component threshold of 0.80. Its random split was not recorded. The bundled script sets a fixed seed for new runs, so its results can differ from the figures below. [Original MATLAB results table](figures/matlab-comparison-table.png)

![Original MATLAB training-set scatter plot showing the three Iris species projected onto the first two principal components](figures/matlab-pca-scatter.png)

| KNN on four features | PCA + KNN on two components |
| --- | --- |
| ![Original holdout confusion matrix for four-feature KNN, with one misclassified virginica](figures/matlab-knn-confusion.png) | ![Original holdout confusion matrix for PCA plus KNN, with two misclassified samples](figures/matlab-pca-knn-confusion.png) |

[Original SVD scatter plot](figures/matlab-svd-scatter.png) · [SVD + KNN confusion matrix](figures/matlab-svd-knn-confusion.png) · [PCA scree plot](figures/matlab-pca-scree.png) · [SVD scree plot](figures/matlab-svd-scree.png)

## Evaluation

1. Set aside a stratified holdout of about 15% for the final test. Use the same holdout and nine training folds for all three configurations.
2. Within each fold, fit standardization and any projection using the fold's training samples. Apply those fitted transformations to the validation samples.
3. Choose `k` for each configuration using mean validation accuracy. Refit on the full training set and report accuracy and a confusion matrix on the holdout.

MATLAB's `pca` uses SVD by default. On the same centered training data, both branches project onto the same leading directions when they retain the same number of components. The selection rules differ. The PCA branch sums explained-variance fractions, proportional to squared singular values. The explicit SVD branch sums fractions of the singular values themselves. A common threshold can therefore retain different numbers of components.

## Run in MATLAB

Install MATLAB with **Statistics and Machine Learning Toolbox**, open the repository folder as the current folder, and run this in the Command Window.

```matlab
knn
```

[The script](knn.m) loads `fisheriris` directly and prints the CV results by `k`, the summary table, and the test confusion matrices. It also opens scatter plots and the component-selection plots. Change `threshold` near the top to try a different cutoff. The reported timing is the mean duration of 50 calls to `fitcknn` on already-prepared features. It excludes preprocessing and prediction.


[MATLAB documentation for PCA](https://www.mathworks.com/help/stats/pca.html) · [Fisher Iris data in MATLAB](https://www.mathworks.com/help/stats/classification-example.html)
