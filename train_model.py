import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import pickle

# Load dataset
print("Loading dataset...")
df = pd.read_csv('House_Rent_Dataset.csv')

# Data preprocessing
print("Preprocessing data...")

# Handle missing values
df = df.dropna()

# Encode categorical variables
label_encoders = {}
categorical_columns = ['Location', 'Property Type', 'Furnishing Status']

for col in categorical_columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# Define features and target
feature_columns = ['Location', 'Property Type', 'Bedroom', 'Bathroom', 'Area', 'Floor', 'Furnishing Status']
X = df[feature_columns]
y = df['Rent']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest model
print("Training model...")
model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# Evaluate model
train_score = model.score(X_train, y_train)
test_score = model.score(X_test, y_test)
print(f"Training R² Score: {train_score:.4f}")
print(f"Testing R² Score: {test_score:.4f}")

# Save model
print("Saving model...")
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("Model training complete!")
print(f"Model saved to model.pkl")
