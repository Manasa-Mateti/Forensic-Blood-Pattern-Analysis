# FORENSIC BLOOD PATTERN ML ETL PROJECT

# Step 1: Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix


# Step 2: EXTRACT - Create blood dataset

data = {
    "drop_diameter": [3.2,5.1,3.5,5.5,3.1,5.8,3.3,5.3,3.6,5.6],
    "circularity": [0.85,0.60,0.82,0.58,0.88,0.55,0.84,0.59,0.81,0.57],
    "impact_angle": [90,45,85,40,88,35,87,42,86,38],
    "stain_length": [3.3,6.5,3.7,7.0,3.2,7.5,3.4,6.8,3.6,7.2],
    "person_type": ["Victim","Suspect","Victim","Suspect","Victim","Suspect","Victim",
                    "Suspect","Victim","Suspect"]
}

df = pd.DataFrame(data)

print("Extracted Dataset:")
print(df)


# Step 3: TRANSFORM

df["person_type"] = df["person_type"].map({
    "Victim":0,
    "Suspect":1
})

print("\nTransformed Dataset:")
print(df)


# Step 4: VISUALIZATION

# Scatter plot
plt.figure()
sns.scatterplot(
    x="drop_diameter",
    y="impact_angle",
    hue="person_type",
    data=df
)

plt.title("Blood Pattern Analysis")
plt.xlabel("Drop Diameter")
plt.ylabel("Impact Angle")

plt.show()


# Distribution plot
plt.figure()
sns.histplot(df["drop_diameter"], kde=True)

plt.title("Blood Drop Diameter Distribution")

plt.show()


# Step 5: LOAD - Prepare ML

X = df[[
    "drop_diameter",
    "circularity",
    "impact_angle",
    "stain_length"
]]

y = df["person_type"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# Step 6: Train ML model

model = RandomForestClassifier()

model.fit(X_train, y_train)


# Step 7: Predict

y_pred = model.predict(X_test)

print("\nPredictions:", y_pred)
print("Actual:", y_test.values)


# Step 8: Accuracy

accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", accuracy*100, "%")


# Step 9: Confusion Matrix

cm = confusion_matrix(y_test, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt="d")

plt.title("Confusion Matrix")

plt.show()


# Step 10: Predict new blood sample

new_sample = [[5.4,0.59,42,6.9]]

result = model.predict(new_sample)

print("\nNew Blood Evidence Prediction:")

if result[0] == 1:
    print("Blood belongs to SUSPECT")
else:
    print("Blood belongs to VICTIM")