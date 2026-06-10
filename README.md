# 📈 Sales Prediction Strategy using Machine Learning

## 📌 Project Overview
This project involves building a predictive machine learning model to forecast future sales based on advertising expenditure across different platforms (TV, Radio, and Newspaper). The goal is to analyze the effectiveness of each advertising channel, identify synergies between them, and provide data-driven, actionable insights to optimize business marketing strategies.

## 🎯 Objectives
- **Predict Sales:** Forecast future sales based on historical advertising spend.
- **Evaluate Platform Impact:** Determine which advertising channel yields the highest Return on Investment (ROI).
- **Identify Synergies:** Analyze how concurrent advertising (e.g., TV + Radio) creates multiplicative growth.
- **Provide Actionable Insights:** Deliver clear recommendations for budget allocation to maximize revenue.

## 🛠️ Tech Stack & Libraries
- **Language:** Python
- **Data Manipulation:** `pandas`, `numpy`
- **Data Visualization:** `matplotlib`, `seaborn`
- **Machine Learning:** `scikit-learn` (Linear Regression, Train-Test Split, MSE, R²)
- **Environment:** VS Code (Jupyter Interactive Window)

## 📂 Dataset
The dataset (`Advertising.csv`) contains 200 records detailing the advertising budget (in thousands of dollars) spent on TV, Radio, and Newspaper, alongside the corresponding overall sales generated.

*Features:*
- `TV`: Budget allocated to TV advertising.
- `Radio`: Budget allocated to Radio advertising.
- `Newspaper`: Budget allocated to Newspaper advertising.
- `Sales` (Target): Total sales revenue generated.

## ⚙️ Methodology

1. **Data Preparation & Cleaning:** - Inspected the dataset for missing values (none found).
   - Removed redundant structural columns to streamline the dataset.
   
2. **Exploratory Data Analysis (EDA):**
   - Generated correlation matrices and scatter plots to visualize the relationship between individual platforms and overall sales.
   - Discovered that TV ($0.78$) and Radio ($0.57$) have strong positive correlations with sales, while Newspaper ($0.22$) is negligible.

3. **Feature Engineering & Modeling:**
   - **Baseline Model:** Trained a standard Multiple Linear Regression model using TV, Radio, and Newspaper as independent variables ($R^2$ Score: $0.899$).
   - **Synergy Model:** Engineered an interaction feature (`TV_Radio` = TV × Radio) to account for cross-platform marketing momentum. This improved model accuracy significantly ($R^2$ Score: $0.974$).

4. **Model Evaluation:**
   - Evaluated both models using Mean Squared Error (MSE) and $R^2$ accuracy scoring, visualizing actual vs. predicted values to confirm the fit.

## 📊 Key Findings & Business Insights

Based on the statistical weights (coefficients) of the Synergy Model, the following strategic recommendations were established:

1. **Prioritize Combined TV & Radio Campaigns:** The interaction variable proved that running concurrent campaigns on TV and Radio creates a "synergy multiplier effect," boosting sales far more effectively than spending the same amount on isolated channels.
2. **Phase Out Newspaper Budget:** The coefficient for Newspaper spend is mathematically negligible. Budgets allocated to print should be immediately paused or redirected, as they yield virtually zero return on bottom-line sales.
3. **Scale Radio for Tight Budgets:** Per dollar spent individually, Radio provides a slightly stronger stand-alone boost to sales than TV. 
   ```bash
   git clone [https://github.com/YourUsername/Sales-Prediction.git](https://github.com/YourUsername/Sales-Prediction.git)# CodeAlpha_Sales_pred
