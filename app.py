
from flask import Flask, render_template, request
from pathlib import Path
import joblib

# Create the Flask application
app = Flask(__name__)

# Locate the project folder
project_folder = Path(__file__).parent

# Locate the saved machine learning model
model_path = project_folder / "enron_spam_model.pkl"

# Check whether the model exists
if not model_path.is_file():
    raise FileNotFoundError(
        "Model not found. Run train_enron_model.py first."
    )

# Load the trained machine learning model
model = joblib.load(model_path)


# Define the home page
@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    probabilities = None
    email_text = ""

    # Check whether the user submitted an email
    if request.method == "POST":

        email_text = request.form.get(
            "email_text", ""
        ).strip()

        if email_text:

            # Classify the submitted email
            prediction = model.predict([email_text])[0]

            # Obtain prediction probabilities
            probability_values = model.predict_proba(
                [email_text]
            )[0]

            probabilities = {
                category: round(probability * 100, 2)
                for category, probability
                in zip(model.classes_, probability_values)
            }

            if prediction == "spam":
                result = "SPAM"
            else:
                result = "HAM (LEGITIMATE)"

    return render_template(
        "index.html",
        result=result,
        probabilities=probabilities,
        email_text=email_text
    )


# Run the application
if __name__ == "__main__":
    app.run(debug=True)
