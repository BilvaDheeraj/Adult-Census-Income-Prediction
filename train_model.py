import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os

print("Loading dataset...")
data_path = "adult.csv"
if not os.path.exists(data_path):
    print(f"Error: {data_path} not found.")
    exit(1)

df = pd.read_csv(data_path)

# Handle missing values
# In adult.csv, missing values are often represented as '?'
df.replace('?', np.nan, inplace=True)

# Drop rows with missing target
df.dropna(subset=['income'], inplace=True)

print("Preparing features and target...")
X = df.drop('income', axis=1)
y = df['income']

# Encode target variable
# income is usually '<=50K' or '>50K'
# Let's map it explicitly to handle variations like '<=50K.'
y = y.apply(lambda x: 1 if '>50K' in x else 0)

# Identify numerical and categorical columns
categorical_cols = X.select_dtypes(include=['object', 'category']).columns
numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns

print("Building preprocessing pipeline...")
# Preprocessing for numerical data
numerical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# Preprocessing for categorical data
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

# Bundle preprocessing for numerical and categorical data
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_cols),
        ('cat', categorical_transformer, categorical_cols)
    ])

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

best_model = None
best_accuracy = 0
best_model_name = ""

print("Training models...")
results = {}

pipeline_preprocessor_fitted = None

for name, model in models.items():
    print(f"Training {name}...")
    # Bundle preprocessing and modeling code in a pipeline
    clf = Pipeline(steps=[('preprocessor', preprocessor),
                          ('model', model)])
    
    # Preprocessing of training data, fit model 
    clf.fit(X_train, y_train)
    
    # save preprocessor explicitly on first run to decouple model and preprocessor if needed
    if pipeline_preprocessor_fitted is None:
        pipeline_preprocessor_fitted = clf.named_steps['preprocessor']

    # Preprocessing of validation data, get predictions
    preds = clf.predict(X_test)
    
    accuracy = accuracy_score(y_test, preds)
    results[name] = accuracy
    print(f"{name} Accuracy: {accuracy:.4f}")
    
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = clf
        best_model_name = name

print("\n--- Model Evaluation Summary ---")
for name, acc in results.items():
    print(f"{name}: {acc:.4f}")

print(f"\nBest Model: {best_model_name} with Accuracy: {best_accuracy:.4f}")

# Optional: Print detailed report for the best model
y_pred_best = best_model.predict(X_test)
print(f"\nClassification Report for {best_model_name}:")
print(classification_report(y_test, y_pred_best))
print(f"Confusion Matrix for {best_model_name}:")
print(confusion_matrix(y_test, y_pred_best))


print("Saving best model and preprocessor...")
# Save the entire pipeline (preprocessor + model)
joblib.dump(best_model, 'best_model.pkl')
print("Model saved to 'best_model.pkl'.")

