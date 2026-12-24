# ML Assignment 07: New Regression and Classification Algorithms

In class we learned Linear, Multiple Linear, SVR, Decision Tree and Random Forest for regression, and Logistic Regression, KNN, Naive Bayes, SVM, Decision Tree and Random Forest for classification.
For this assignment I researched algorithms that were not covered in class:

- Regression: Ridge Regression and Lasso Regression
- Classification: Linear Discriminant Analysis (LDA) and Quadratic Discriminant Analysis (QDA)

## What the new algorithms do

| Algorithm | Type | Simple idea |
| --- | --- | --- |
| Ridge (L2) | Regression | Linear Regression with a penalty on big coefficients. All coefficients become smaller, which reduces overfitting. |
| Lasso (L1) | Regression | Like Ridge, but it can shrink some coefficients to exactly 0, so it removes unimportant columns. |
| LDA | Classification | Separates the classes with a straight line (linear boundary). |
| QDA | Classification | Like LDA, but the boundary can be curved. |

`alpha` is the strength of the penalty in Ridge and Lasso. A bigger alpha means a stronger penalty.

## Part 1: Regression (Insurance charges)

**Dataset:** `Insurance.csv`, 1338 rows and 7 columns (age, sex, bmi, children, smoker, region, charges). The output is `charges`.

**Pre-processing:**
- Converted text columns to numbers with `pd.get_dummies(drop_first=True)`.
- Inputs: 8 columns (age, bmi, children, sex_male, smoker_yes, region_northwest, region_southeast, region_southwest).
- Split: `test_size=0.30`, `random_state=0` (936 training rows, 402 test rows).
- Used StandardScaler, because the Ridge and Lasso penalty depends on the size of the coefficients.

**Results (R2 score on the test data):**

| # | Model | alpha | R2 | File |
| --- | --- | --- | --- | --- |
| 1 | Ridge | 1 | 0.7908 | `finalized_model_ridge_linear1.sav` |
| 2 | Ridge | 10 | 0.7901 | `finalized_model_ridge_linear2.sav` |
| 3 | Lasso | 1 | 0.7909 | `finalized_model_lasso_linear1.sav` |
| 4 | Lasso | 100 | 0.7891 | `finalized_model_lasso_linear2.sav` |

For comparison, Multiple Linear Regression in Assignment 06 gave R2 = 0.7909.

**What I found:**
- Ridge and Lasso with a small alpha give almost the same R2 as Multiple Linear Regression. This data has only 8 input columns, so there is not much overfitting to fix.
- When alpha is bigger, R2 goes down a little, because the penalty makes the model too simple.
- Lasso with alpha=100 set the coefficients of `sex_male` and `region_northwest` to exactly 0, and R2 dropped only a little (0.7909 to 0.7891). So Lasso found that these two columns are not very useful.

## Part 2: Classification (Social Network Ads)

**Dataset:** `Social_Network_Ads.csv`, 400 rows and 5 columns (User ID, Gender, Age, EstimatedSalary, Purchased). The output is `Purchased` (0 = not purchased, 1 = purchased; 257 zeros and 143 ones).

**Pre-processing:**
- Converted Gender to a number with `pd.get_dummies(drop_first=True)` (Gender_Male).
- Dropped `User ID` because it is only an ID.
- Inputs: Age, EstimatedSalary, Gender_Male.
- Split: `test_size=1/3`, `random_state=0` (266 training rows, 134 test rows).

**Results (accuracy on the test data):**

| # | Model | Accuracy | Correct / 134 | Confusion matrix | File |
| --- | --- | --- | --- | --- | --- |
| 1 | LDA | 0.87 | 116 | [[79, 6], [12, 37]] | `finalized_model_lda1.sav` |
| 2 | QDA | 0.91 | 122 | [[78, 7], [5, 44]] | `finalized_model_qda1.sav` |

**What I found:**
- QDA gave a higher accuracy than LDA (0.91 vs 0.87). This suggests a curved boundary separates the two classes better than a straight line for this data.
- The test set has only 134 rows, and the difference is 6 rows. So QDA is better here, but this is one split, and the difference should not be treated as very large.

## Files

- `Regression/01_Ridge_Regression.ipynb`: Ridge models
- `Regression/02_Lasso_Regression.ipynb`: Lasso models
- `Regression/Insurance.csv`: regression data
- `Classification/03_LDA_Classification.ipynb`: LDA model
- `Classification/04_QDA_Classification.ipynb`: QDA model
- `Classification/Social_Network_Ads.csv`: classification data
- `.sav` files: the saved models (4 regression, 2 classification)
