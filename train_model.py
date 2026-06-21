import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import joblib

# Load dataset
data = pd.read_csv("house_data.csv")

# Convert Location into numeric values
data['Location'] = data['Location'].astype('category').cat.codes

# Features
X = data[['Area', 'Bedrooms', 'Bathrooms', 'Location']]
y = data['Price']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Accuracy
accuracy = r2_score(y_test, predictions)

print("Model Accuracy:", accuracy)

# Save model
joblib.dump(model, "model.pkl")
joblib.dump(accuracy, "accuracy.pkl")

print("Model trained successfully")