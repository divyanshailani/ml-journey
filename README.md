# ML Journey 🚀

My hands-on ML learning repo. Each notebook applies one algorithm on the **Used Cars (CarDekho)** dataset — predicting car prices from features like brand, engine, mileage, age, and more.

## Dataset

**Source**: [CarDekho on Kaggle](https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho)  
**Size**: 8128 cars, 13 raw features → 16 engineered features after cleaning  
**Task**: Predict `selling_price` (regression) + price category (classification)

## Notebooks

| # | Topic | Algorithm | Status |
|---|-------|-----------|--------|
| 01 | Linear Regression | `LinearRegression`, `Ridge`, `Lasso` | ✅ Covered |
| 02 | Logistic Regression | `LogisticRegression` | ✅ Covered |
| 03 | KNN | `KNeighborsRegressor`, `KNeighborsClassifier` | ✅ Covered |
| 04 | Naive Bayes | `GaussianNB` | ✅ Covered |
| 05 | Decision Trees | `DecisionTreeRegressor`, `DecisionTreeClassifier` | ⏳ Next |
| 06 | Random Forest | `RandomForestRegressor` | ⏳ |
| 07 | Gradient Boosting | `GradientBoostingRegressor`, `XGBRegressor` | ⏳ |
| 08 | SVM | `SVR`, `SVC` | ⏳ |
| 09 | K-Means Clustering | `KMeans` | ⏳ |
| 10 | PCA | `PCA` | ⏳ |

## Setup

```bash
python3 scripts/prepare_data.py   # clean data → data/cars_clean.csv
jupyter notebook                   # open notebooks
```
