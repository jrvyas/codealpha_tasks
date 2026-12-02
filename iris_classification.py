import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import confusion_matrix

# Load dataset
iris = load_iris()

# convert dataset into dataframe
df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

# Add target coloumns
df['species']=iris.target

# Convert target names into species names
df['species'] = df['species'].map(
    dict(enumerate(iris.target_names))
)

#Displays 1st 5 rows
print(df.head())

# Dataset information
print("\n Dataset information:")
print(df.info())

#Statistical summary
print("\nStatistical Summary:")
print(df.describe())

#Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Count each flower species
print("\nSpecies Distributtion")
print(df['species'].value_counts())

# Visualize species count
plt.figure(figsize=(7,5))

sns.countplot(data= df, x ='species')

plt.title("Distribution of Iris Species")
plt.xlabel("Species")
plt.ylabel("Count")

plt.savefig("plots/species_distribution.png",
            dpi=300, bbox_inches="tight")

plt.show()

# Pairplot to compare all features
sns.pairplot(df, hue='species')

plt.suptitle("Iris Dataset Pairplot", y = 1.02)

plt.savefig("plots/iris_pairplot.png",
            dpi=300, bbox_inches="tight")
plt.show()

# Select numerical columns
numerical_df = df.select_dtypes(include=np.number)

# Calculate correlation
correlation = numerical_df.corr()

# Plot heatmap
plt.figure(figsize=(8,6))

sns.heatmap(
    correlation,
    annot = True,
    cmap='coolwarm',
    fmt='.2f'
)
plt.title("Feature Correlation Heatmap")
plt.savefig("plots/correlation_heatmap.png",
            dpi=300, bbox_inches="tight")

plt.show()

# Seperate features and target 

x = df.drop('species',axis= 1)
y= df['species']

print("Features:")
print(x.head())

print("\nTarget:")
print(y.head())

x_train, x_test, y_train, y_test = train_test_split(
    x,y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training data:", x_train.shape)
print("Training data:", x_test.shape)

# Create Model
model = LogisticRegression(max_iter=200)

# Train model
model.fit(x_train,y_train)
print("Model training completed successfully")


# Predict test data
y_pred = model.predict(x_test)

# Calculate acuuracy
accuracy = accuracy_score(y_test,y_pred)

print("Model Acuuracy:", accuracy *100, "%")

print("\nClassification Report:")
print(classification_report(y_test,y_pred))

cm = confusion_matrix(y_test,y_pred)

print("Confusion Matrix:")
print(cm)

# Confusion matrix visualization
plt.figure(figsize=(6,4))

sns.heatmap(cm, annot=True, fmt='d',cmap='Blues',
xticklabels=['setosa', 'versicolor', 'virginica'],
yticklabels=['setosa','versicolor', 'virginica'])

plt.xlabel("Predicted Species")
plt.ylabel("Actual Species")
plt.title("Confusion Matrix")

os.makedirs("plots", exist_ok=True)
plt.savefig("plots/confusion_matrix.png",
            dpi=300, bbox_inches="tight")


plt.show()

# Actual vs predicted Results

results = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred
    

})

os.makedirs("results", exist_ok=True)

results.to_csv("results/prediction_results.csv", index=False)

print("Prediction results saved successfully!")

# Save Trained Model 
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/iris_model.pk1")

print("Model saved successfully!")


# Save classification Report
report = classification_report(y_test,y_pred,output_dict=True)

report_df = pd.DataFrame(report).transpose()

report_df.to_csv("results/classification_report.csv")
print("Classification report saved successfully!")