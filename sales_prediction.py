# %% [markdown]
# ## Step 1: Import Libraries and Load Data

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset
df = pd.read_csv('Advertising.csv')

# Drop the index column if it shows up as 'Unnamed: 0'
if 'Unnamed: 0' in df.columns:
    df = df.drop(columns=['Unnamed: 0'])

print("--- Data Structure Preview ---")
print(df.head())
print("\n--- Missing Values Check ---")
print(df.info())

# %% [markdown]
# ## Step 2: Exploratory Data Analysis (EDA)

# %%
print("--- Correlation Matrix ---")
print(df.corr())

# Set theme and plot relationships
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
sns.regplot(x='TV', y='Sales', data=df, ax=axes[0], color='blue')
axes[0].set_title('TV vs Sales')
sns.regplot(x='Radio', y='Sales', data=df, ax=axes[1], color='green')
axes[1].set_title('Radio vs Sales')
sns.regplot(x='Newspaper', y='Sales', data=df, ax=axes[2], color='red')
axes[2].set_title('Newspaper vs Sales')
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Step 3: Train-Test Split & Baseline Regression Model

# %%
# Define baseline features and target variable
X = df[['TV', 'Radio', 'Newspaper']]
y = df['Sales']

# Split into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize and train model
base_model = LinearRegression()
base_model.fit(X_train, y_train)

# Predict and Evaluate
y_pred_base = base_model.predict(X_test)
print(f"Baseline Model MSE: {mean_squared_error(y_test, y_pred_base):.4f}")
print(f"Baseline Model R2 Score: {r2_score(y_test, y_pred_base):.4f}")

# %% [markdown]
# ## Step 4: Advanced Synergy Feature Engineering

# %%
# Create an interaction term mimicking budget synergy
df_engineered = df.copy()
df_engineered['TV_Radio'] = df_engineered['TV'] * df_engineered['Radio']

# Update target and features
X_int = df_engineered[['TV', 'Radio', 'Newspaper', 'TV_Radio']]
X_train_i, X_test_i, y_train_i, y_test_i = train_test_split(X_int, y, test_size=0.2, random_state=42)

# Train the synergy model
int_model = LinearRegression()
int_model.fit(X_train_i, y_train_i)

# Predict and Evaluate
y_pred_int = int_model.predict(X_test_i)
print(f"Synergy Model MSE: {mean_squared_error(y_test_i, y_pred_int):.4f}")
print(f"Synergy Model R2 Score: {r2_score(y_test_i, y_pred_int):.4f}")

# %% [markdown]
# ## Step 5: Visualizing Model Performance

# %%
plt.figure(figsize=(12, 5))

# Subplot 1: Baseline
plt.subplot(1, 2, 1)
plt.scatter(y_test, y_pred_base, color='blue', alpha=0.6, label='Predicted')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Fit')
plt.xlabel('Actual Sales')
plt.ylabel('Predicted Sales')
plt.title('Baseline Model Performance')
plt.legend()

# Subplot 2: Synergy Model
plt.subplot(1, 2, 2)
plt.scatter(y_test_i, y_pred_int, color='green', alpha=0.6, label='Predicted')
plt.plot([y_test_i.min(), y_test_i.max()], [y_test_i.min(), y_test_i.max()], 'r--', lw=2, label='Perfect Fit')
plt.xlabel('Actual Sales')
plt.ylabel('Predicted Sales')
plt.title('Synergy Model Performance')
plt.legend()

plt.tight_layout()
plt.show()

# %% [markdown]
# ## Step 6: ROI & Coefficient Analysis

# %%
coefficients = pd.DataFrame(int_model.coef_, X_int.columns, columns=['Coefficient Value'])
print(f"Model Intercept (Baseline Sales): {int_model.intercept_:.4f}\n")
print(coefficients)
# %%
