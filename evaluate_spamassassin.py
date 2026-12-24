
import joblib
from pathlib import Path
from email import policy
from email.parser import BytesParser

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# --------------------------------------------------
# 1. SET PROJECT PATHS
# --------------------------------------------------

project_folder = Path(__file__).parent
dataset_folder = project_folder / "dataset"

model_path = project_folder / "enron_spam_model.pkl"


# --------------------------------------------------
# 2. LOAD THE TRAINED ENRON MODEL
# --------------------------------------------------

if not model_path.is_file():
    raise FileNotFoundError(
        "Model not found. Run train_enron_model.py first."
    )

model = joblib.load(model_path)


# --------------------------------------------------
# 3. EXTRACT EMAIL CONTENT
# --------------------------------------------------

def extract_email(file_path):

    try:
        with open(file_path, "rb") as file:
            message = BytesParser(
                policy=policy.default
            ).parse(file)

        subject = message.get("subject", "")

        body = ""

        if message.is_multipart():

            body_part = message.get_body(
                preferencelist=("plain",)
            )

            if body_part is not None:
                body = body_part.get_content()

        else:
            body = message.get_content()

        email_text = f"Subject: {subject}\n\n{body}"

        return email_text.strip()

    except Exception:
        return ""


# --------------------------------------------------
# 4. LOAD SPAMASSASSIN DATASET
# --------------------------------------------------

emails = []
true_labels = []

ham_folder = dataset_folder / "easy_ham"
spam_folder = dataset_folder / "spam"


# Load legitimate emails

for file_path in ham_folder.rglob("*"):

    if file_path.is_file() and file_path.name != "cmds":

        email_text = extract_email(file_path)

        if email_text:
            emails.append(email_text)
            true_labels.append("ham")


# Load spam emails

for file_path in spam_folder.rglob("*"):

    if file_path.is_file() and file_path.name != "cmds":

        email_text = extract_email(file_path)

        if email_text:
            emails.append(email_text)
            true_labels.append("spam")


# --------------------------------------------------
# 5. DISPLAY DATASET INFORMATION
# --------------------------------------------------

print("\nSPAMASSASSIN INDEPENDENT EVALUATION")
print("-----------------------------------")

print("Total emails:", len(emails))
print("Legitimate emails:", true_labels.count("ham"))
print("Spam emails:", true_labels.count("spam"))


# --------------------------------------------------
# 6. CLASSIFY EMAILS
# --------------------------------------------------

predictions = model.predict(emails)


# --------------------------------------------------
# 7. EVALUATE MODEL PERFORMANCE
# --------------------------------------------------

accuracy = accuracy_score(
    true_labels,
    predictions
)

print("\nMODEL PERFORMANCE")
print("-----------------")

print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")

print(
    classification_report(
        true_labels,
        predictions,
        labels=["ham", "spam"],
        zero_division=0
    )
)

print("Confusion Matrix:")

print(
    confusion_matrix(
        true_labels,
        predictions,
        labels=["ham", "spam"]
    )
)


# --------------------------------------------------
# 8. INVESTIGATE FALSE POSITIVES
# --------------------------------------------------

print("\nFALSE POSITIVE INVESTIGATION")
print("----------------------------")

false_positive_indices = [
    i for i in range(len(true_labels))
    if true_labels[i] == "ham"
    and predictions[i] == "spam"
]

print("False positives:", len(false_positive_indices))

for index in false_positive_indices[:5]:

    print("\n" + "=" * 60)

    print("EMAIL NUMBER:", index + 1)
    print("ACTUAL CATEGORY: HAM")
    print("PREDICTED CATEGORY: SPAM")

    print("\nEMAIL CONTENT:")

    print(emails[index][:1500])

    print("=" * 60)


# --------------------------------------------------
# 9. INVESTIGATE FALSE NEGATIVES
# --------------------------------------------------

print("\nFALSE NEGATIVE INVESTIGATION")
print("----------------------------")

false_negative_indices = [
    i for i in range(len(true_labels))
    if true_labels[i] == "spam"
    and predictions[i] == "ham"
]

print("False negatives:", len(false_negative_indices))

for index in false_negative_indices[:5]:

    print("\n" + "=" * 60)

    print("EMAIL NUMBER:", index + 1)
    print("ACTUAL CATEGORY: SPAM")
    print("PREDICTED CATEGORY: HAM")

    print("\nEMAIL CONTENT:")

    print(emails[index][:1500])

    print("=" * 60)


# --------------------------------------------------
# 10. END OF EVALUATION
# --------------------------------------------------

print("\nINDEPENDENT EVALUATION COMPLETED.")
