import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import joblib

# Load datasets
train = pd.read_csv("Train.csv")
test = pd.read_csv("Test.csv")
print("Dataset loaded successfully!")
print("Columns in the dataset:")
print(train.columns.tolist())
print("First 5 rows of training data:")
print(train.head())

print("\nTraining data info:")
print(train.info())

print("\nMissing values in training dataset:")
print(train.isnull().sum())

# Handle missing values
train['Item_Weight'].fillna(train['Item_Weight'].mean(), inplace=True)
train['Outlet_Size'].fillna(train['Outlet_Size'].mode()[0], inplace=True)
test['Item_Weight'].fillna(test['Item_Weight'].mean(), inplace=True)
test['Outlet_Size'].fillna(test['Outlet_Size'].mode()[0], inplace=True)

print("\nAfter handling missing values:")
print(train.isnull().sum())

# Visualizations
plt.figure(figsize=(10, 6))
sns.histplot(train['Item_Outlet_Sales'], bins=30, kde=True, color='blue')
plt.title('Distribution of Item Outlet Sales')
plt.show()

plt.figure(figsize=(10, 6))
sns.boxplot(x='Outlet_Type', y='Item_Outlet_Sales', data=train)
plt.title('Item Outlet Sales by Outlet Type')
plt.xticks(rotation=45)
plt.show()

# Encode categorical columns
categorical_columns = ['Item_Fat_Content', 'Item_Type', 'Outlet_Identifier',
                       'Outlet_Size', 'Outlet_Location_Type', 'Outlet_Type']
label_encoders = {}

for col in categorical_columns:
    if col in train.columns:
        le = LabelEncoder()
        # Combine train and test to fit encoder on all possible values
        combined = pd.concat([train[col], test[col]], axis=0,
                             ignore_index=True).astype(str)
        le.fit(combined)
        train[col] = le.transform(train[col].astype(str))
        test[col] = le.transform(test[col].astype(str))
        label_encoders[col] = le

print("All categorical columns encoded successfully")

# Prepare training data
x = train.drop(['Item_Identifier', 'Item_Outlet_Sales',
                'Outlet_Identifier'], axis=1)
y = train['Item_Outlet_Sales']

# Split data
x_train, x_val, y_train, y_val = train_test_split(
    x, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(x_train, y_train)
y_pred = model.predict(x_val)

print("\nModel Performance:")
print("R^2 Score:", r2_score(y_val, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_val, y_pred)))

# Save model
joblib.dump(model, 'big_mart.pkl')
print("\nModel saved as 'big_mart.pkl'")

# Visualization of predictions
plt.figure(figsize=(8, 5))
sns.scatterplot(x=y_val, y=y_pred)
plt.xlabel('Actual Sales')
plt.ylabel('Predicted Sales')
plt.title('Actual vs Predicted Sales')
plt.show()
