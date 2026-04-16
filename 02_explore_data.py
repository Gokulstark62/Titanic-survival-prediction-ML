# 02_explore_data.py
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the data
df = pd.read_csv('titanic_data.csv')

# Set style for better looking plots
sns.set_style("whitegrid")

# Figure 1: How many survived?
plt.figure(figsize=(10, 6))

plt.subplot(2, 2, 1)
survival_counts = df['Survived'].value_counts()
plt.pie(survival_counts, labels=['Died', 'Survived'], autopct='%1.1f%%', 
        colors=['#ff9999', '#66b3ff'])
plt.title('Survival Ratio')

# Figure 2: Survival by gender
plt.subplot(2, 2, 2)
sns.barplot(x='Sex', y='Survived', data=df, palette='Set2')
plt.title('Survival Rate by Gender')
plt.ylabel('Survival Rate')

# Figure 3: Survival by passenger class
plt.subplot(2, 2, 3)
sns.barplot(x='Pclass', y='Survived', data=df, palette='Set1')
plt.title('Survival Rate by Class')
plt.ylabel('Survival Rate')
plt.xlabel('Passenger Class (1=Upper, 3=Lower)')

# Figure 4: Age distribution of survivors vs non-survivors
plt.subplot(2, 2, 4)
sns.histplot(data=df, x='Age', hue='Survived', bins=30, alpha=0.6)
plt.title('Age Distribution by Survival')
plt.xlabel('Age')

plt.tight_layout()
plt.show()

# Print interesting findings
print("\n📊 KEY FINDINGS:")
print(f"- Overall survival rate: {df['Survived'].mean()*100:.1f}%")
print(f"- Female survival rate: {df[df['Sex']=='female']['Survived'].mean()*100:.1f}%")
print(f"- Male survival rate: {df[df['Sex']=='male']['Survived'].mean()*100:.1f}%")
print(f"- 1st class survival rate: {df[df['Pclass']==1]['Survived'].mean()*100:.1f}%")
print(f"- 3rd class survival rate: {df[df['Pclass']==3]['Survived'].mean()*100:.1f}%")
