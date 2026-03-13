import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib  # Preferred over pickle for ML models

# 1. Load your synthetic data
df = pd.read_csv('rejections.csv')

# Convert categorical 'scheme' to numbers so the model can read it
df_encoded = pd.get_dummies(df, columns=['scheme'])

X = df_encoded.drop('rejected', axis=1)
y = df_encoded['rejected']

# 2. Initialize and Train the model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# 3. Create the .pkl file
filename = 'model.pkl'
joblib.dump(model, filename)

print(f"Success! {filename} has been created in your current directory.")