import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# --- STEP 1: Data Table ---
df = pd.read_csv('hous_data.csv')
print("--- Step 1: Raw Data Sample ---")
print(df[['Area', 'Bedrooms', 'Bathrooms', 'Floors', 'Price']].head()) #

# --- STEP 2: Feature Selection (Multivariate) ---
# Hum multiple columns use kar rahe hain behtar accuracy ke liye
X = df[['Area', 'Bedrooms', 'Bathrooms', 'Floors']]
y = df['Price']

# --- STEP 3: Train-Test Split (80/20) ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- STEP 4: Model Training ---
model = LinearRegression()
model.fit(X_train, y_train)

# --- STEP 5: Predictions & Evaluation ---
y_pred = model.predict(X_test)
accuracy = r2_score(y_test, y_pred)
error = mean_absolute_error(y_test, y_pred)

print(f"\n--- Step 2: Model Performance ---")
print(f"Accuracy (R2 Score): {accuracy:.2f}")
print(f"Mean Absolute Error: ${error:.2f}")

# --- STEP 6: Professional Dashboard (Graphs) ---
plt.figure(figsize=(15, 10))

# 1. Actual vs Predicted (Accuracy Graph)
plt.subplot(2, 2, 1)
sns.scatterplot(x=y_test, y=y_pred, alpha=0.6, color='blue')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.title('Actual vs Predicted Prices')

# 2. Residuals (Error Distribution)
plt.subplot(2, 2, 2)
sns.histplot((y_test - y_pred), kde=True, color='purple')
plt.title('Error Distribution (Residuals)')

# 3. Area vs Price with Regression Line
plt.subplot(2, 2, 3)
sns.regplot(data=df, x='Area', y='Price', scatter_kws={'alpha':0.3}, line_kws={'color':'green'})
plt.title('Price Trend by Area')

# 4. Feature Importance (Correlation)
plt.subplot(2, 2, 4)
sns.heatmap(df[['Area', 'Bedrooms', 'Bathrooms', 'Floors', 'Price']].corr(), annot=True, cmap='YlGnBu')
plt.title('Feature Correlation Heatmap')

plt.tight_layout()
plt.show()

# --- STEP 7: New Real-World Prediction ---
print("\n--- Step 3: Custom Prediction ---")
# Example: Area=3000, Bed=4, Bath=3, Floors=2
new_house = [[3000, 4, 3, 2]]
price_guess = model.predict(new_house)
print(f"Predicted Price for a 3000 sqft house: ${price_guess[0]:,.2f}")