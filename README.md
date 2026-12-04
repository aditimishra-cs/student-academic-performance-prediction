# Student Performance Predictor

An academic machine-learning project that uses a **Multilayer Perceptron (MLP)** to estimate whether a student is likely to pass or fail Mathematics based on selected demographic, family, and study-related factors.

**Course:** Neural Computation and Applications  
**Dataset:** UCI Student Performance — Mathematics  
**Notebook:** `student_academic_performance_prediction_final.ipynb`

> Educational prototype only. Predictions are estimates, not guarantees, and should not be used as the sole basis for academic decisions.

## Project Overview

The notebook performs binary classification:
- **Fail (0):** Mathematics final grade (`G3`) below 10
- **Pass (1):** Mathematics final grade (`G3`) of 10 or above

Earlier grades (`G1` and `G2`) are excluded from input features to avoid direct leakage from prior grades. The workflow includes data loading, feature selection, preprocessing, a stratified train/test split, MLP comparisons, hyperparameter tuning with 5-fold cross-validation, a majority-class baseline, evaluation, and an interactive dashboard.

## Dataset

UCI Student Performance — Mathematics:
- **395 rows**, **33 columns**
- Target distribution: **130 Fail**, **265 Pass**
- Missing values in selected features: **0**
- Training set: **316 records (80%)**
- Test set: **79 records (20%)**

## Methodology

1. Load the UCI Mathematics dataset.
2. Define the target using `G3` (Fail below 10; Pass at least 10).
3. Select demographic, family, and study-related features, excluding `G1` and `G2`.
4. Preprocess numerical and categorical variables inside model pipelines.
5. Create a stratified 80/20 train/test split.
6. Train fixed MLP architectures `(16, 8)` and `(32, 16, 8)`.
7. Tune an MLP using `GridSearchCV` with 5-fold `StratifiedKFold`, optimizing **Macro F1**.
8. Select the model using training cross-validation results.
9. Evaluate on the held-out test set and compare with a majority-class baseline.
10. Use the interactive widget dashboard to explore sample predictions.

## Results

### Training cross-validation

| Metric | Result |
|---|---:|
| Best 5-fold CV Macro F1 | 61.26% |
| Selected model | Tuned MLP |
| Best hyperparameters | `hidden_layer_sizes=(8,)`, `alpha=0.01`, `learning_rate_init=0.001` |

### Held-out test-set comparison

| Model | Accuracy | Precision | Recall | F1-score | Macro F1 | Iterations |
|---|---:|---:|---:|---:|---:|---:|
| MLP (16, 8) | 62.03% | 70.91% | 73.58% | 72.22% | 56.11% | 1374 |
| MLP (32, 16, 8) | 58.23% | 66.67% | 75.47% | 70.80% | 48.73% | 489 |
| **Tuned MLP** | **65.82%** | **72.41%** | **79.25%** | **75.68%** | **59.11%** | **1555** |
| Majority-class baseline | 67.09% | — | — | 80.30%* | 40.15% | 0 |

\*The baseline predicts Pass for every record; the F1-score shown is its Pass-class F1. It does not identify Fail cases. Macro F1 gives a more balanced view of both classes.

### Selected model class-level metrics

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Fail | 48% | 38% | 43% | 26 |
| Pass | 72% | 79% | 76% | 53 |

The tuned MLP has a higher Macro F1 than the majority-class baseline, reflecting more balanced performance across Pass and Fail. Its accuracy (65.82%) is slightly lower than the baseline (67.09%). Fail-class recall is 38%, so the model misses some failing students.

## Interactive Dashboard

The notebook contains an ipywidgets dashboard where users can enter age, parents' education, study time, past failures, absences, health, free time, going out, and selected yes/no indicators to receive an estimated Pass/Fail prediction.

Add screenshots to `assets/` and embed them here:

```markdown
![Student Performance Predictor dashboard](assets/dashboard.png)

![MLP model comparison](assets/model-comparison.png)
```

## Repository Contents

```text
student-academic-performance-prediction/
├── student_academic_performance_prediction_final.ipynb
├── README.md
├── requirements.txt
├── .gitignore
└── assets/
    ├── dashboard.png
    └── model-comparison.png
```

The screenshots are optional until added.

## Run the Project

### Google Colab
1. Upload `student_academic_performance_prediction_final.ipynb` to Google Colab.
2. Choose **Runtime → Run all**.
3. Run the notebook to load data, train/evaluate the models, and render the dashboard.
4. Try sample values in the interactive dashboard.

### Local environment
Install dependencies:

```bash
pip install -r requirements.txt
```

Open the notebook in Jupyter Notebook or JupyterLab.

## Requirements

Python and common data-science libraries:
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
- ipywidgets
- ucimlrepo

See `requirements.txt` for package details.

## Limitations

- The dataset is small (395 records), and results can vary by split.
- The test set contains 79 records, so metrics have uncertainty.
- Fail-class recall is limited (38%).
- The data comes from a specific Mathematics student dataset and may not generalize to other schools, subjects, regions, or cohorts.
- The model finds patterns in the data; it does not establish causation.
- Predictions are estimates and are not guarantees of academic outcomes.

## Learning Outcomes

- Building MLP classifiers with scikit-learn
- Preprocessing mixed numerical and categorical features using pipelines
- Evaluating binary classification using precision, recall, F1, and Macro F1
- Hyperparameter tuning with 5-fold cross-validation
- Comparing a model with a simple baseline
- Building an interactive ipywidgets prediction interface

## Acknowledgements

Dataset: UCI Machine Learning Repository, **Student Performance** dataset.
