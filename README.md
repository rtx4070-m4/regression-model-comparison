# Regression Model Comparison

![Python](https://img.shields.io/badge/Python-3.10-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-success)
![License](https://img.shields.io/badge/License-MIT-green)

A complete **machine learning regression project** that compares the performance of **Linear Regression** and **Polynomial Regression** on the California Housing dataset.

The goal of this project is to demonstrate how different regression models behave on real-world data and how model complexity affects prediction performance.

---

# Project Overview

Regression models are widely used in predictive analytics to estimate continuous values.

In this project we:

* Load a real-world housing dataset
* Perform preprocessing and feature scaling
* Train two regression models
* Evaluate performance using multiple metrics
* Visualize prediction accuracy
* Compare model performance

This project demonstrates a **typical machine learning workflow used in real-world data science projects**.

---

# Dataset

Dataset used:

**California Housing Dataset**

Source: scikit-learn datasets module

Dataset characteristics:

| Property        | Value              |
| --------------- | ------------------ |
| Samples         | 20,640             |
| Features        | 8                  |
| Target Variable | Median House Value |
| Data Type       | Tabular            |

The dataset contains information about housing districts in California including income, housing age, population, and location.

---

# Machine Learning Workflow

The pipeline implemented in this project:

```id="flow1"
Dataset Loading
      ↓
Data Preprocessing
      ↓
Feature Scaling
      ↓
Train/Test Split
      ↓
Linear Regression
Polynomial Regression
      ↓
Model Evaluation
      ↓
Performance Visualization
```

---

# Project Architecture

```id="structure1"
regression-model-comparison
│
├── data
│   └── dataset.csv
│
├── notebooks
│   └── regression_analysis.ipynb
│
├── src
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── models.py
│   ├── evaluation.py
│   └── visualization.py
│
├── results
│   ├── linear_predictions.png
│   ├── polynomial_predictions.png
│   ├── linear_residuals.png
│   └── polynomial_residuals.png
│
├── requirements.txt
├── main.py
└── README.md
```

---

# Regression Models

## 1 Linear Regression

Linear Regression models the relationship between independent variables and the target variable as a linear function.

Mathematical form:

```
y = β0 + β1x1 + β2x2 + ... + βnxn
```

Advantages:

* Simple and interpretable
* Fast training
* Works well for linear relationships

Limitations:

* Cannot capture nonlinear patterns.

---

## 2 Polynomial Regression

Polynomial Regression extends Linear Regression by adding polynomial terms to capture nonlinear relationships.

Example:

```
y = β0 + β1x + β2x² + β3x³
```

Advantages:

* Captures nonlinear patterns
* More flexible model

Limitations:

* Higher risk of overfitting
* Increased model complexity

---

# Model Evaluation Metrics

The models are evaluated using the following metrics:

| Metric   | Description                      |
| -------- | -------------------------------- |
| MAE      | Mean Absolute Error              |
| MSE      | Mean Squared Error               |
| RMSE     | Root Mean Squared Error          |
| R² Score | Proportion of variance explained |

These metrics provide insights into prediction accuracy and model reliability.

---

# Model Comparison

| Model                 | MAE            | MSE      | RMSE     | R²     |
| --------------------- | -------------- | -------- | -------- | ------ |
| Linear Regression     | Lower          | Moderate | Moderate | Good   |
| Polynomial Regression | Slightly Lower | Lower    | Lower    | Better |

### Observations

Polynomial regression typically performs better because:

* It can capture nonlinear patterns in the dataset.
* Housing price relationships are rarely strictly linear.

However, polynomial regression may overfit if the degree becomes too large.

---

# Example Visualizations

The project generates several plots:

### Actual vs Predicted Values

Shows how well the model predictions match actual housing prices.

### Residual Plot

Shows prediction errors to identify bias or systematic errors.

Generated plots are saved in the **results/** directory.

---

# Installation

Clone the repository:

```id="clone1"
git clone https://github.com/rtx4070-m4/regression-model-comparison.git
cd regression-model-comparison
```

Install dependencies:

```id="install1"
pip install -r requirements.txt
```

---

# Running the Project

Run the full pipeline:

```id="run1"
python main.py
```

The script will:

1. Load the dataset
2. Preprocess and scale features
3. Train Linear Regression model
4. Train Polynomial Regression model
5. Evaluate both models
6. Generate prediction and residual plots

---

# Technologies Used

Python ecosystem tools used in this project:

* Python
* pandas
* numpy
* scikit-learn
* matplotlib
* seaborn
* Jupyter Notebook

---

# Future Improvements

Possible extensions for this project:

* Ridge Regression
* Lasso Regression
* Cross-validation
* Hyperparameter tuning
* Feature importance analysis
* Model deployment using Streamlit
* Docker containerization

---

# Author

**Tanuj Chaudhary**

Machine Learning & Data Science Projects

GitHub
https://github.com/rtx4070-m4

---

# License

This project is licensed under the MIT License.
