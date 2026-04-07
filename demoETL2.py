# FORENSIC ML ETL PROJECT

# Step 1: Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix


# Step 2: EXTRACT - Create forensic dataset

data = {
    "ridge_count": [120,140,130,150,125,155,128,148,132,152],
    "ridge_density": [0.65,0.72,0.68,0.75,0.66,0.78,0.67,0.74,0.69,0.77],
    "core_angle": [45,52,47,55,46,58,48,54,49,57],
    "pattern_type": [1,2,1,2,1,2,1,2,1,2],
    "criminal": ["Yes","No","Yes","No","Yes","No","Yes","No","Yes","No"]
}

df = pd.DataFrame(data)

print("Dataset:")
print(df)


# Step 3: TRANSFORM

# Convert Yes/No to 1/0
df["criminal"] = df["criminal"].map({"Yes":1, "No":0})

print("\nTransformed Dataset:")
print(df)


# Step 4: VISUALIZATION

# Plot ridge_count vs criminal
plt.figure()
sns.scatterplot(x="ridge_count", y="ridge_density", hue="criminal", data=df)

plt.title("Fingerprint Ridge Analysis")
plt.xlabel("Ridge Count")
plt.ylabel("Ridge Density")

plt.show()


# Plot pattern type distribution
plt.figure()
sns.countplot(x="pattern_type", hue="criminal", data=df)

plt.title("Fingerprint Pattern vs Criminal")

plt.show()


# Step 5: LOAD (Prepare ML model)

X = df[["ridge_count", "ridge_density", "core_angle", "pattern_type"]]
y = df["criminal"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# Step 6: Train ML model

model = DecisionTreeClassifier()

model.fit(X_train, y_train)


# Step 7: Prediction

y_pred = model.predict(X_test)

print("\nPredictions:", y_pred)
print("Actual:", y_test.values)


# Step 8: Accuracy

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy*100, "%")


# Step 9: Confusion Matrix Visualization

cm = confusion_matrix(y_test, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt="d")

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()


# Step 10: Predict new forensic fingerprint

new_data = [[135, 0.70, 50, 1]]

result = model.predict(new_data)

print("\nNew Fingerprint Prediction:")
if result[0] == 1:
    print("Criminal fingerprint detected")
else:
    print("Normal fingerprint")