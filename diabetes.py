import joblib
import pandas as pd
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# Load the diabetes dataset
data = load_diabetes()
df = pd.read_csv("diabetes.csv")
#print(df.head())

# Separate features and target variable
x = df[['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']]
y = df[['Outcome']]

print("Missing values", df.isnull().sum())

col_with_zero = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
df[col_with_zero] = df[col_with_zero].replace(0, np.nan)

df.fillna(df.median(), inplace = True)

print(df.isnull().sum())

# initialize the classifier
clf = LogisticRegression(max_iter = 200)

# split for training and testing
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 42)

# fit the model
clf.fit(x_train, y_train)

# make predictions

y_pred = clf.predict(x_test)

# Evaluate the model

print(classification_report(y_test, y_pred))

# Save the model to a file
joblib.dump(clf, 'diabetes_model.pkl')