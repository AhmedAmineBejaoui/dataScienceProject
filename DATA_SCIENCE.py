from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# Resolve dataset paths relative to this script, not a machine-specific directory.
DATA_DIR = Path(__file__).resolve().parent / "titanic"
train_data = pd.read_csv(DATA_DIR / "train.csv")
test_data = pd.read_csv(DATA_DIR / "test.csv")

# Inspect the training data.
print(train_data.head())
print(train_data.info())
print(train_data.describe(include="all"))

# Define numerical and categorical features.
numeric_features = ["Age", "Pclass", "SibSp", "Parch"]
categorical_features = ["Sex", "Embarked"]

# Imputation is performed inside the pipeline, after the train/validation split,
# to avoid calculating imputation statistics from validation data.
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

model_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression())
])

X = train_data.drop(
    columns=["Survived", "Name", "Ticket", "Cabin", "PassengerId"]
)
y = train_data["Survived"]

X_train, X_validation, y_train, y_validation = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model_pipeline.fit(X_train, y_train)
y_pred = model_pipeline.predict(X_validation)

accuracy = accuracy_score(y_validation, y_pred)
print(f"Validation accuracy: {accuracy}")

cv_scores = cross_val_score(model_pipeline, X_train, y_train, cv=5)
print(f"Cross-validation accuracy: {cv_scores.mean()}")

# Generate the Kaggle-style submission from the unlabeled test set.
X_test_data = test_data.drop(
    columns=["Name", "Ticket", "Cabin", "PassengerId"]
)
predictions = model_pipeline.predict(X_test_data)

submission = pd.DataFrame({
    "PassengerId": test_data["PassengerId"],
    "Survived": predictions
})
submission.to_csv("submission.csv", index=False)
