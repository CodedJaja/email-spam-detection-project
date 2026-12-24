import pandas as pd
import joblib

from pathlib import Path
from email import policy
from email.parser import BytesParser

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


# ==========================================================
# 1. LOCATE DATASET FOLDERS
# ==========================================================

project_folder = Path(__file__).parent

spam_folder = project_folder / "dataset" / "spam"
ham_folder = project_folder / "dataset" / "easy_ham"

# Check that both folders exist
if not spam_folder.is_dir() or not ham_folder.is_dir():
    raise FileNotFoundError(
        "Dataset folders not found. Check that dataset/spam "
        "and dataset/easy_ham exist."
    )


# ==========================================================
# 2. LOAD AND EXTRACT EMAIL MESSAGES
# ==========================================================

def load_emails(folder, label):

    emails = []

    for file_path in folder.rglob("*"):

        if not file_path.is_file():
            continue

        if file_path.name == "cmds":
            continue

        try:
            with open(file_path, "rb") as file:
                message = BytesParser(
                    policy=policy.default
                ).parsebytes(file.read())

            subject = str(message.get("subject", ""))

            body = []

            if message.is_multipart():

                for part in message.walk():

                    if part.get_content_type() != "text/plain":
                        continue

                    if part.get_content_disposition() == "attachment":
                        continue

                    try:
                        body.append(part.get_content())

                    except Exception:
                        continue

            else:

                if message.get_content_type() == "text/plain":

                    try:
                        body.append(message.get_content())

                    except Exception:
                        pass

            email_text = subject + "\n" + "\n".join(body)

            if email_text.strip():

                emails.append({
                    "email": email_text,
                    "label": label
                })

        except Exception:
            continue

    return emails


# Load spam and legitimate emails

spam_emails = load_emails(spam_folder, "spam")
ham_emails = load_emails(ham_folder, "ham")


# ==========================================================
# 3. PREPARE AND CLEAN DATASET
# ==========================================================

data = pd.DataFrame(spam_emails + ham_emails)

data = data.dropna()

data = data.drop_duplicates(subset=["email"])

data = data[data["email"].str.strip() != ""]

if data.empty or data["label"].nunique() < 2:
    raise ValueError(
        "The dataset must contain both spam and legitimate emails."
    )

print("\nDATASET INFORMATION")

print("Total emails:", len(data))

print("\nClass distribution:")
print(data["label"].value_counts())

# Save the prepared dataset

dataset_path = project_folder / "email_dataset.csv"

data.to_csv(dataset_path, index=False)

print("\nDataset saved successfully!")


# ==========================================================
# 4. SPLIT DATASET INTO TRAINING AND TESTING SETS
# ==========================================================

X = data["email"]

y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nDATASET SPLITTING")

print("Training emails:", len(X_train))

print("Testing emails:", len(X_test))


# ==========================================================
# 5. DEFINE MACHINE LEARNING ALGORITHMS
# ==========================================================

models = {

    "Multinomial Naive Bayes": MultinomialNB(),

    "Complement Naive Bayes": ComplementNB(),

    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    )
}


# ==========================================================
# 6. TRAIN AND EVALUATE EACH MODEL
# ==========================================================

results = []

trained_models = {}

for name, classifier in models.items():

    print("\n========================================")
    print("MODEL:", name)
    print("========================================")

    model = Pipeline([

        ("tfidf", TfidfVectorizer(
            stop_words="english",
            max_features=30000,
            ngram_range=(1, 2)
        )),

        ("classifier", classifier)

    ])

    # Train the model

    model.fit(X_train, y_train)

    # Make predictions

    predictions = model.predict(X_test)

    # Calculate accuracy

    accuracy = accuracy_score(y_test, predictions)

    # Display evaluation results

    print("\nAccuracy:", round(accuracy, 4))

    print("\nClassification Report:")

    print(classification_report(
        y_test,
        predictions,
        labels=["ham", "spam"],
        zero_division=0
    ))

    print("Confusion Matrix:")

    print(confusion_matrix(
        y_test,
        predictions,
        labels=["ham", "spam"]
    ))

    # Store model and evaluation results

    report = classification_report(
        y_test,
        predictions,
        labels=["ham", "spam"],
        output_dict=True,
        zero_division=0
    )

    spam_precision = report["spam"]["precision"]

    spam_recall = report["spam"]["recall"]

    spam_f1 = report["spam"]["f1-score"]

    results.append({

        "Model": name,

        "Accuracy": accuracy,

        "Spam Precision": spam_precision,

        "Spam Recall": spam_recall,

        "Spam F1-score": spam_f1

    })

    trained_models[name] = model


# ==========================================================
# 7. COMPARE MODEL PERFORMANCE
# ==========================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Spam F1-score",
    ascending=False
)

print("\n========================================")
print("MODEL PERFORMANCE COMPARISON")
print("========================================")

print(results_df.to_string(index=False))


# ==========================================================
# 8. SELECT AND SAVE THE BEST MODEL
# ==========================================================

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

model_path = project_folder / "email_spam_model.pkl"

joblib.dump(best_model, model_path)

print("\n========================================")

print("BEST MODEL:", best_model_name)

print("Best model saved successfully!")

print("Saved as:", model_path.name)



# ==========================================================
# 9. TEST THE SELECTED MODEL WITH SAMPLE EMAILS
# ==========================================================

test_emails = [

    "Congratulations! You have won 5 million naira. "
    "Click here to claim your prize.",

    "Your university examination timetable is now available. "
    "Please check your student portal.",

    "Your bank statement is ready. "
    "Please log in to view your account."

]

print("\n========================================")
print("SAMPLE EMAIL CLASSIFICATION")
print("========================================")

for email in test_emails:

    prediction = best_model.predict([email])[0]

    probabilities = best_model.predict_proba([email])[0]

    classes = best_model.classes_

    print("\nEmail:", email)

    print("Prediction:", prediction.upper())

    for category, probability in zip(classes, probabilities):

        print(
            category.upper() + " probability:",
            round(probability * 100, 2), "%"
        )

