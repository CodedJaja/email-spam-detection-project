import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Locate the cleaned dataset
project_folder = Path(__file__).parent
dataset_path = project_folder / "dataset" / "enron_cleaned.csv"

data = pd.read_csv(dataset_path)

print("Total emails:", len(data))

# Separate email text from classification labels
X = data["email"]
y = data["label"]

# Split into 70% training and 30% temporary data
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# Divide the temporary data equally
# into validation and testing sets
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\nDATASET SPLITTING")
print("Training emails:", len(X_train))
print("Validation emails:", len(X_val))
print("Testing emails:", len(X_test))

# Define the three algorithms
models = {
    "Multinomial Naive Bayes": MultinomialNB(),

    "Complement Naive Bayes": ComplementNB(),

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    )
}

results = []
trained_models = {}

# Train and validate each model
for name, classifier in models.items():

    print("\n========================================")
    print("TRAINING:", name)
    print("========================================")

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            stop_words="english",
            max_features=30000,
            ngram_range=(1, 2)
        )),
        ("classifier", classifier)
    ])

    # Train using only the training dataset
    model.fit(X_train, y_train)

    # Predict using the validation dataset
    predictions = model.predict(X_val)

    report = classification_report(
        y_val,
        predictions,
        labels=["ham", "spam"],
        output_dict=True,
        zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_val, predictions),
        "Spam Precision": report["spam"]["precision"],
        "Spam Recall": report["spam"]["recall"],
        "Spam F1-score": report["spam"]["f1-score"]
    })

    trained_models[name] = model

# Compare validation results
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Spam F1-score",
    ascending=False
)

print("\nMODEL VALIDATION RESULTS")
print(results_df.to_string(index=False))

# Save the comparison results
results_df.to_csv(
    project_folder / "enron_model_comparison.csv",
    index=False
)

# Select the best model using validation F1-score
best_model_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_model_name]

print("\nBEST MODEL:", best_model_name)

# Evaluate the selected model on the untouched test set
test_predictions = best_model.predict(X_test)

print("\nFINAL TEST RESULTS")

print("Accuracy:", round(
    accuracy_score(y_test, test_predictions), 4
))

print("\nClassification Report:")
print(classification_report(
    y_test,
    test_predictions,
    labels=["ham", "spam"],
    zero_division=0
))

print("Confusion Matrix:")
print(confusion_matrix(
    y_test,
    test_predictions,
    labels=["ham", "spam"]
))

# Save the selected model and its TF-IDF vectorizer
model_path = project_folder / "enron_spam_model.pkl"
joblib.dump(best_model, model_path)

print("\nModel saved successfully!")
print("Saved as:", model_path.name)