# 05_predict_new.py
import pandas as pd
import joblib

# Load the trained model
model = joblib.load('titanic_model.pkl')

print("🤖 Model loaded successfully!")

# Example 1: A rich young woman in first class
passenger1 = pd.DataFrame([{
    'Pclass': 1,      # First class
    'Sex': 1,         # Female
    'Age': 28,
    'SibSp': 0,       # No siblings/spouse
    'Parch': 0,       # No parents/children
    'Fare': 100.0,
    'Embarked': 1,    # Cherbourg
    'FamilySize': 0
}])

# Example 2: A poor young man in third class
passenger2 = pd.DataFrame([{
    'Pclass': 3,      # Third class
    'Sex': 0,         # Male
    'Age': 24,
    'SibSp': 1,       # One sibling
    'Parch': 0,
    'Fare': 8.05,
    'Embarked': 0,    # Southampton
    'FamilySize': 1
}])

# Example 3: A mother with child in second class
passenger3 = pd.DataFrame([{
    'Pclass': 2,      # Second class
    'Sex': 1,         # Female
    'Age': 32,
    'SibSp': 0,
    'Parch': 2,       # Two children
    'Fare': 25.0,
    'Embarked': 0,    # Southampton
    'FamilySize': 2
}])

# Make predictions
pred1 = model.predict(passenger1)[0]
prob1 = model.predict_proba(passenger1)[0][1]

pred2 = model.predict(passenger2)[0]
prob2 = model.predict_proba(passenger2)[0][1]

pred3 = model.predict(passenger3)[0]
prob3 = model.predict_proba(passenger3)[0][1]

# Display results
print("\n" + "="*50)
print("PREDICTIONS")
print("="*50)

print("\n👤 Passenger 1 (Rich young woman, 1st class):")
print(f"   Prediction: {'✅ SURVIVED' if pred1 == 1 else '❌ DIED'}")
print(f"   Survival chance: {prob1*100:.1f}%")

print("\n👤 Passenger 2 (Poor young man, 3rd class):")
print(f"   Prediction: {'✅ SURVIVED' if pred2 == 1 else '❌ DIED'}")
print(f"   Survival chance: {prob2*100:.1f}%")

print("\n👤 Passenger 3 (Mother with children, 2nd class):")
print(f"   Prediction: {'✅ SURVIVED' if pred3 == 1 else '❌ DIED'}")
print(f"   Survival chance: {prob3*100:.1f}%")

# Interactive prediction
print("\n" + "="*50)
print("TRY YOUR OWN PREDICTION")
print("="*50)

try:
    print("\nEnter passenger details:")
    pclass = int(input("Class (1, 2, or 3): "))
    sex = int(input("Sex (0=Male, 1=Female): "))
    age = float(input("Age: "))
    sibsp = int(input("Number of siblings/spouse: "))
    parch = int(input("Number of parents/children: "))
    fare = float(input("Ticket fare: "))
    embarked = int(input("Embarked (0=S, 1=C, 2=Q): "))
    
    new_passenger = pd.DataFrame([{
        'Pclass': pclass, 'Sex': sex, 'Age': age,
        'SibSp': sibsp, 'Parch': parch, 'Fare': fare,
        'Embarked': embarked, 'FamilySize': sibsp + parch
    }])
    
    pred = model.predict(new_passenger)[0]
    prob = model.predict_proba(new_passenger)[0][1]
    
    print(f"\n📊 Prediction: {'SURVIVED' if pred == 1 else 'DIED'}")
    print(f"📈 Survival probability: {prob*100:.1f}%")
except:
    print("\n❌ Invalid input. Run the script again to try.")
