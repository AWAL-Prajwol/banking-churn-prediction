# Banking Customer Churn Prediction

## Overview

This project analyzes a bank customer dataset to predict customer churn using various machine learning models. The analysis includes data exploration, preprocessing, visualization, model training, evaluation, and hyperparameter tuning. The goal is to identify customers likely to churn and provide insights for retention strategies.

The project is implemented in a Jupyter Notebook (`Banking_Customer_Churn_Pred.ipynb`) using Python libraries such as Pandas, Scikit-learn, Seaborn, and Imbalanced-learn.

## Dataset

The dataset used is `Bank Customer Churn Prediction.csv`, which contains information about bank customers including:
- Customer demographics (age, gender, country)
- Account details (credit score, balance, products number, tenure)
- Behavioral indicators (credit card ownership, active membership)
- Target variable: Churn (1 for churned, 0 for retained)

The dataset has 10,000 rows and 12 columns (after dropping the customer ID).

## Key Features of the Analysis

### Data Exploration and Cleaning
- Loaded and inspected the dataset for structure, missing values, and duplicates.
- Dropped the `customer_id` column as it's not useful for modeling.
- Handled class imbalance using SMOTE (Synthetic Minority Over-sampling Technique).

### Data Visualization
- Churn distribution analysis with count plots and pie charts.
- Categorical variable analysis (country, gender, products number, etc.) with churn overlays.
- Numerical variable distributions (credit score, age, salary, balance) using histograms and box plots.
- Correlation heatmap to identify feature relationships.

### Preprocessing
- One-hot encoding for categorical variables (`country`, `gender`).
- Train-validation-test split (60%-20%-20%).
- Feature scaling using StandardScaler.

### Model Training and Evaluation
Trained and evaluated multiple classification models:
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree
- Random Forest
- Naive Bayes
- Multi-Layer Perceptron (Neural Network)

Each model was evaluated on validation and test sets using metrics like precision, recall, F1-score, and AUC-ROC.

### Hyperparameter Tuning
- Performed RandomizedSearchCV on the Random Forest model to optimize hyperparameters.
- Best model selected based on AUC-ROC score.

### Results Visualization
- Confusion matrix heatmap for the best model.
- ROC curve plot with AUC score.

## Requirements

To run this notebook, you need the following Python libraries:
- pandas
- matplotlib
- seaborn
- numpy
- scikit-learn
- imbalanced-learn

You can install them using pip:
```
pip install pandas matplotlib seaborn numpy scikit-learn imbalanced-learn
```

## Usage

1. Clone or download this repository.
2. Ensure the dataset file `Bank Customer Churn Prediction.csv` is in the same directory as the notebook.
3. Open the notebook `Banking_Customer_Churn_Pred.ipynb` in Jupyter Notebook or JupyterLab.
4. Run the cells sequentially to reproduce the analysis.

The notebook is self-contained and includes all necessary code for data loading, processing, modeling, and evaluation.

## Key Findings

- The dataset shows class imbalance (more non-churned customers).
- SMOTE was used to balance the training data.
- Random Forest performed well after hyperparameter tuning, achieving high AUC-ROC scores.
- Visualizations reveal insights like higher churn rates among certain demographics and account types.
