# Wafer Map Defect Classification (WM-811K)

Classifying defect patterns on semiconductor wafer maps using a random forest with engineered spatial features, a CNN, and an ensemble of both.

In a fab, the pattern of failed dies on a wafer points to which process step went wrong. Recognizing these patterns automatically helps engineers trace yield problems to their root cause faster.

## Results

| Model | Macro F1 |
|---|---|
| Random forest, 4 features (baseline) | 0.62 |
| Random forest, 8 features | 0.80 |
| CNN | 0.75 |
| **Ensemble (RF + CNN)** | **0.84** |

Evaluated on a held-out test set of 34,590 wafers. Macro F1 is used because ~85% of wafers have no defect pattern, so accuracy alone is misleading.

## Approach
1. **Baseline:** random forest on 4 whole-wafer features (failure rate, radial distribution, edge and center concentration)
2. **Diagnosis:** the confusion matrix showed small, local defects (Loc, Edge-Loc, Scratch) were being misclassified as "none"
3. **Cluster features:** added features describing the largest connected group of failed dies (size, location, elongation), which raised macro F1 from 0.62 to 0.80
4. **CNN:** trained on wafer images resized to 32×32, with softened class weights and early stopping
5. **Ensemble:** averaged the probabilities of both models

## Key findings
- The CNN did better on blob-shaped defects, while the feature-based model was much better on thin scratches. Combining them beat either model alone.
- Fully balanced class weights caused the CNN to over-flag clean wafers. Softening the weights fixed this.
- Scratch remains the hardest class (recall ~0.46), since faint scratches are easily confused with clean wafers.

## Data
[WM-811K wafer map dataset](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map): 811,457 wafer maps from real production, of which 172,950 are expert-labeled across 9 classes. Source: Wu et al., *IEEE Transactions on Semiconductor Manufacturing*, 2015. The dataset is not included in this repo.

## Tools
Python · pandas · NumPy · scikit-learn · TensorFlow/Keras · SciPy · OpenCV · Kaggle (GPU)

## Files
- `wafer-map-project.ipynb`: full notebook with code, explanations, and outputs
