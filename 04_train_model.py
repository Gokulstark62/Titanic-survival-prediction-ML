# 04_train_model.py
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# Load cleaned data
X_train = pd.read_csv('X_train.csv')
X_test = pd.read_csv('X_test.csv')
y_train = pd.read_csv('y_train.csv').values.ravel()  # .ravel() makes it 1D
y_test = pd.read_csv('y_test.csv').values.ravel()

print("📊 Training Data Shape:", X_train.shape)
print("🎯 Target Data Shape:", y_train.shape)

# Create Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42)

print("\n🤖 Training model...")
model.fit(X_train, y_train)
print("✅ Model trained!")

# Make predictions
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"\n📈 Model Accuracy: {accuracy*100:.2f}%")

# Detailed performance report
print("\n📋 Detailed Classification Report:")
print(classification_report(y_test, y_pred, 
      target_names=['Died', 'Survived']))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\n📊 Confusion Matrix:")
print("                 Predicted")
print("                 Died  Survived")
print(f"Actual Died     {cm[0,0]:5d}  {cm[0,1]:5d}")
print(f"Actual Survived {cm[1,0]:5d}  {cm[1,1]:5d}")

# Feature importance (which factors mattered most)
feature_importance = pd.DataFrame({
    'Feature': X_train.columns,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\n🔑 Most Important Features:")
for i, row in feature_importance.head(5).iterrows():
    print(f"  {row['Feature']}: {row['Importance']:.3f}")

# Save the model
joblib.dump(model, 'titanic_model.pkl')
print("\n💾 Model saved as 'titanic_model.pkl'")
