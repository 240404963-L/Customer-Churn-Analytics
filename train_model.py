import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
import pandas as pd
from sqlalchemy import create_engine, URL
from getpass import getpass

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# 1. Database connection
url = URL.create(
    drivername="postgresql+psycopg2",
    username="postgres",
    password=getpass("Database password: "),
    host="localhost",
    port=5432,
    database="customer_churn_db"
)

engine = create_engine(url)

# 2. Load data from PostgreSQL
df = pd.read_sql_query(
    "SELECT * FROM customers ORDER BY customer_id;",
    engine
)

# 3. Data cleaning
df["total_charges"] = pd.to_numeric(
    df["total_charges"], errors="coerce"
)

df = df.dropna(subset=["total_charges"]).copy()
df["churn"] = df["churn"].map({"Yes": 1, "No": 0})

# 4. Features and target
X = df.drop(columns=["customer_id", "churn"])
y = df["churn"]

# 5. Numerical and categorical columns
numeric_features = [
    "senior_citizen",
    "tenure",
    "monthly_charges",
    "total_charges"
]

categorical_features = [
    col for col in X.columns
    if col not in numeric_features
]

# 6. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 7. Data preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", StandardScaler(), numeric_features),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)

# 8. Create model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

# 9. Train model
model.fit(X_train, y_train)

# 10. Make predictions
y_pred = model.predict(X_test)

# 11. Model evaluation
print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

print("\n--- MODEL PERFORMANCE ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall: {recall_score(y_test, y_pred):.4f}")
print(f"F1-score: {f1_score(y_test, y_pred):.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 12. Calculate churn probabilities
y_probability = model.predict_proba(X_test)[:, 1]

# 13. Prepare prediction results
predictions = pd.DataFrame({
    "customer_id": df.loc[X_test.index, "customer_id"].to_numpy(),
    "actual_churn": y_test.to_numpy(),
    "predicted_churn": y_pred,
    "churn_probability": y_probability.round(5),
    "model_name": "Logistic Regression"
})

# 14. Save predictions to PostgreSQL
from sqlalchemy import text

with engine.begin() as conn:
    conn.execute(text(
        "DELETE FROM predictions "
        "WHERE model_name = 'Logistic Regression'"
    ))

    predictions.to_sql(
        "predictions",
        conn,
        if_exists="append",
        index=False
    )


print("\nPredictions saved successfully!")
print("Total saved predictions:", len(predictions))

engine.dispose()

# 15. Create Random Forest model

rf_model = Pipeline([
    ("preprocessor", clone(preprocessor)),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    ))
])

# 16. Train Random Forest

rf_model.fit(X_train, y_train)

# 17. Random Forest predictions

rf_pred = rf_model.predict(X_test)
rf_probability = rf_model.predict_proba(X_test)[:, 1]

# 18. Random Forest evaluation

print("\n--- RANDOM FOREST PERFORMANCE ---")

print(f"Accuracy: {accuracy_score(y_test, rf_pred):.4f}")
print(f"Precision: {precision_score(y_test, rf_pred):.4f}")
print(f"Recall: {recall_score(y_test, rf_pred):.4f}")
print(f"F1-score: {f1_score(y_test, rf_pred):.4f}")
print(f"ROC-AUC: {roc_auc_score(y_test, rf_probability):.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, rf_pred))

print("\nClassification Report:")
print(classification_report(y_test, rf_pred))
# 19. Random Forest Feature Importance

feature_names = rf_model.named_steps[
    "preprocessor"
].get_feature_names_out()

importances = rf_model.named_steps[
    "classifier"
].feature_importances_

feature_importance = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
}).sort_values(
    by="importance",
    ascending=False
)

print("\n--- TOP 10 IMPORTANT FEATURES ---")
print(feature_importance.head(10).to_string(index=False))
# 20. Save trained models

models_dir = Path(__file__).resolve().parent / "models"
models_dir.mkdir(exist_ok=True)

joblib.dump(
    model,
    models_dir / "logistic_regression.joblib"
)

joblib.dump(
    rf_model,
    models_dir / "random_forest.joblib"
)

feature_importance.to_csv(
    models_dir / "feature_importance.csv",
    index=False
)

print("\nModels saved successfully!")
print("Feature importance saved successfully!")

# 21. Prepare Random Forest predictions

rf_predictions = pd.DataFrame({
    "customer_id": df.loc[X_test.index, "customer_id"].to_numpy(),
    "actual_churn": y_test.to_numpy(),
    "predicted_churn": rf_pred,
    "churn_probability": rf_probability.round(5),
    "model_name": "Random Forest"
})

# 22. Save Random Forest predictions

with engine.begin() as conn:
    conn.execute(text(
        "DELETE FROM predictions "
        "WHERE model_name = 'Random Forest'"
    ))

    rf_predictions.to_sql(
        "predictions",
        conn,
        if_exists="append",
        index=False
    )

print("\nRandom Forest predictions saved successfully!")
print("Total Random Forest predictions:", len(rf_predictions))

engine.dispose()