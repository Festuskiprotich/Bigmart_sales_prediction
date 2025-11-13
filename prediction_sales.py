import os
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

model_file = 'big_mart.pkl'
train_file = 'train.csv'
test_file = 'test.csv'

if not os.path.exists(model_file):
    print("Trained model not found. Training a new model...")
    train = pd.read_csv(train_file)

    # Fill missing values
    train['Item_Weight'].fillna(train['Item_Weight'].mean(), inplace=True)
    train['Outlet_Size'].fillna(train['Outlet_Size'].mode()[0], inplace=True)

    # Encode categorical columns
    le = LabelEncoder()
    categorical_cols = ['Item_Fat_Content', 'Item_Type', 'Outlet_Identifier',
                        'Outlet_Size', 'Outlet_Location_Type', 'Outlet_Type']
    for col in categorical_cols:
        if col in train.columns:
            train[col] = le.fit_transform(train[col].astype(str))

    x_train = train.drop(['Item_Identifier', 'Outlet_Identifier',
                          'Item_Outlet_Sales'], axis=1)
    y_train = train['Item_Outlet_Sales']
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(x_train, y_train)
    joblib.dump(model, model_file)
    print("Model trained and saved as 'big_mart.pkl'\n")
else:
    print("Loading existing model...")
    model = joblib.load(model_file)
    print("Model loaded successfully!")

print("Loading test dataset...")
test = pd.read_csv(test_file)
print("Test dataset loaded successfully!")

# Identify numeric and categorical columns
numeric_cols = ['Item_Weight', 'Item_Visibility', 'Item_MRP',
                'Outlet_Establishment_Year']
categorical_cols = ['Item_Fat_Content', 'Item_Type', 'Outlet_Identifier',
                    'Outlet_Size', 'Outlet_Location_Type', 'Outlet_Type']

# Convert numeric columns from string to float
for col in numeric_cols:
    if col in test.columns:
        test[col] = pd.to_numeric(test[col], errors='coerce')

# Fill missing values in numeric columns
if 'Item_Weight' in test.columns:
    test['Item_Weight'].fillna(test['Item_Weight'].mean(), inplace=True)

# Fill missing values in categorical columns
if 'Outlet_Size' in test.columns:
    test['Outlet_Size'].fillna(test['Outlet_Size'].mode()[0], inplace=True)

print("\nEncoding categorical columns...")
le = LabelEncoder()
for col in categorical_cols:
    if col in test.columns:
        test[col] = le.fit_transform(test[col].astype(str))

print("All categorical columns encoded successfully!")
print(test.dtypes)

x_test = test.drop(['Item_Identifier', 'Outlet_Identifier'],
                   axis=1, errors='ignore')
print("\nMaking predictions...")
predictions = model.predict(x_test)
print("Predictions generated successfully!")

output = pd.DataFrame({
    'Item_Identifier': test['Item_Identifier'],
    'Outlet_Identifier': test['Outlet_Identifier'],
    'Item_Outlet_Sales': predictions
})
output.to_csv('Prediction.csv', index=False)
print("\nPredictions saved to 'Prediction.csv'")

print("\nSample predictions:")
print(output.head(10))
