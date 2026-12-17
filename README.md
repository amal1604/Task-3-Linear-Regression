# Task 3: Linear Regression – House Price Prediction

## Project Overview
This project focuses on implementing and understanding Simple Linear Regression and Multiple Linear Regression using Python and Machine Learning libraries.

The objective is to predict house prices based on different housing features and evaluate the performance of regression models using standard evaluation metrics.

## Dataset
- **Dataset:** Housing.csv
- **Total Records:** 545
- **Total Columns:** 13
- **Target Variable:** `price`
- **Input Features:** Area, bedrooms, bathrooms, stories, mainroad, guestroom, basement, hotwaterheating, airconditioning, parking, prefarea and furnishingstatus.

The dataset contains information about houses and their characteristics.

## Technologies and Libraries Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

## Tasks Performed

### 1. Data Loading and Exploration
- Imported the required Python libraries.
- Loaded the Housing.csv dataset using Pandas.
- Displayed the first five records.
- Checked dataset dimensions and column names.
- Examined data types and dataset information.
- Generated statistical summaries using `describe()`.

### 2. Data Preprocessing
- Checked for missing values.
- Identified numerical and categorical columns.
- Converted categorical features into numerical format using One-Hot Encoding.
- Used `drop_first=True` to avoid redundant dummy variables.
- Separated the input features (X) and target variable (y).

### 3. Train-Test Split
- Divided the dataset into 80% training data and 20% testing data.
- Used `train_test_split()` from Scikit-learn.
- Set `random_state=42` for reproducibility.

### 4. Multiple Linear Regression
- Implemented Multiple Linear Regression using `LinearRegression()`.
- Trained the model using multiple housing features.
- Predicted house prices using the testing dataset.

### 5. Simple Linear Regression
- Implemented Simple Linear Regression using only the `area` feature.
- Trained the model to predict house prices based on house area.
- Generated predictions and plotted the regression line.

### 6. Model Evaluation
Evaluated both regression models using:

- **Mean Absolute Error (MAE):** Measures the average absolute difference between actual and predicted prices.
- **Mean Squared Error (MSE):** Measures the average squared prediction error.
- **R² Score:** Measures how much variation in house prices is explained by the model.

### 7. Visualization
Created the following visualizations:

- Actual vs Predicted House Prices
- Simple Linear Regression: Area vs House Price
- Simple vs Multiple Linear Regression Model Comparison

### 8. Coefficient Interpretation
- Displayed the model intercept.
- Examined the coefficients of individual input features.
- Identified positive and negative relationships between features and predicted house prices.

### 9. Model Comparison
Compared Simple and Multiple Linear Regression using MAE, MSE and R² Score to understand their prediction performance.

## Project Structure

```text
TASK 3/
│
├── Data/
│   └── Housing.csv
│
├── outputs/
│   ├── actual_vs_predicted.png
│   ├── simple_linear_regression.png
│   └── model_comparison.png
│
├── main.py
└── README.md
```

## How to Run the Project

1. Install Python on your system.
2. Install the required libraries:

```bash
pip install pandas numpy matplotlib scikit-learn
```

3. Clone or download this repository.
4. Open the project folder in VS Code.
5. Run the following command:

```bash
python main.py
```

6. View the model evaluation results in the terminal and the generated graphs.

## Conclusion

This project provided practical experience in implementing Simple and Multiple Linear Regression for house price prediction.

Simple Linear Regression used house area as its only input feature, while Multiple Linear Regression used several housing features to predict prices.

The models were evaluated using MAE, MSE and R² Score. Visualizations and coefficient analysis helped understand the relationship between housing features and predicted prices.

Through this project, I gained practical knowledge of regression modeling, data preprocessing, model evaluation, visualization and machine learning using Python and Scikit-learn.

## Internship Details

**Program:** AI & ML Internship  
**Task:** Task 3 – Linear Regression  
**Author:** Amal Madre
