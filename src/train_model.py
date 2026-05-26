import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import  accuracy_score,classification_report,confusion_matrix
# ---------------------------------------------------
# CREATE MODELS FOLDER
# ---------------------------------------------------

os.makedirs("../models",exist_ok=True)
# ---------------------------------------------------
# LOAD DATA
# ---------------------------------------------------

df = pd.read_csv("../data/processed/cleaned_car_price.csv")

# ---------------------------------------------------
# FEATURES & TARGET
# ---------------------------------------------------

features = [
    "Year",
    "Engine_Size",
    "Mileage",
    "Doors",
    "Owner_Count"
]

x = df[features]
y = df["Price_Category"]

# ---------------------------------------------------
# TRAIN TEST SPLIT
# ---------------------------------------------------

x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2,random_state=42)

# ---------------------------------------------------
# HYPERPARAMETER TUNING
# ---------------------------------------------------

param_grid = {

    "n_estimators": [
        100,
        200
    ],

    "max_depth": [
        10,
        20,
        None
    ],

    "min_samples_split": [
        2,
        5,
        10
    ],

    "min_samples_leaf": [
        1,
        2,
        4
    ]
}

grid_search = GridSearchCV(estimator=RandomForestClassifier(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)

# ---------------------------------------------------
# TRAIN MODEL
# ---------------------------------------------------

grid_search.fit(x_train,y_train)

# ---------------------------------------------------
# BEST MODEL
# ---------------------------------------------------

model = grid_search.best_estimator_

print("\nBest Parameters:")

print(grid_search.best_params_)

# ---------------------------------------------------
# PREDICTIONS
# ---------------------------------------------------

y_pred = model.predict(x_test)

# ---------------------------------------------------
# EVALUATION
# ---------------------------------------------------

accuracy = accuracy_score(y_test,y_pred)
print("\nModel Performance")
print(f"Accuracy: {accuracy}")
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# ---------------------------------------------------
# CONFUSION MATRIX
# ---------------------------------------------------

cm = confusion_matrix(y_test,y_pred)

# ---------------------------------------------------
# SAVE MODEL
# ---------------------------------------------------

joblib.dump(model,"../models/random_forest_classifier.pkl")

print("\nRandom Forest Classifier saved successfully")