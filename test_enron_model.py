
from pathlib import Path
import joblib

project_folder = Path(__file__).parent
model_path = project_folder / "enron_spam_model.pkl"

if not model_path.is_file():
    raise FileNotFoundError(
        "Model not found. Run train_enron_model.py first."
    )

model = joblib.load(model_path)

print("EMAIL SPAM DETECTION SYSTEM")
print("Paste your complete email below.")
print("Type END on a separate line when finished.")
print("Type EXIT to quit.")

while True:
    print("\nEnter email text:")
    lines = []

    while True:
        line = input()

        if not lines and line.strip().upper() == "EXIT":
            lines = None
            break

        if line.strip().upper() == "END":
            break

        lines.append(line)

    if lines is None:
        print("Session ended.")
        break

    email_text = "\n".join(lines).strip()

    if not email_text:
        print("No email entered. Try again.")
        continue

    prediction = model.predict([email_text])[0]
    probabilities = model.predict_proba([email_text])[0]
    classes = model.classes_

    print("\nPrediction probabilities:")

    for category, probability in zip(classes, probabilities):
        print(
            category.upper(),
            ":",
            round(probability * 100, 2),
            "%"
        )

    if prediction == "spam":
        print("\nPrediction: SPAM")
    else:
        print("\nPrediction: HAM (LEGITIMATE)")
