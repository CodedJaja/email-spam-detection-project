# Email Spam Detection System

A machine learning-based web application that analyses email messages and classifies them as **Spam** or **Ham (Legitimate)**.

This project demonstrates how Natural Language Processing (NLP) and machine learning can be applied to email spam detection. Users can paste an email message into the application and receive a classification result with prediction probabilities.

## Project Overview

Email spam is a common cybersecurity concern. Unsolicited and fraudulent messages can expose users to phishing attempts, scams, malicious links and other online threats.

This project explores the use of machine learning to identify patterns in email messages and distinguish spam from legitimate communication.

Rather than relying entirely on manually defined keywords, the system uses a machine learning model trained on labelled email data.

## Project Objectives

1. Examine machine learning approaches to email spam detection.
2. Obtain and preprocess a labelled email dataset.
3. Train and compare different machine learning classification algorithms.
4. Develop a web application that accepts email messages for analysis.
5. Evaluate the trained model using appropriate classification metrics.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Dataset loading and preprocessing |
| Scikit-learn | Machine learning and model evaluation |
| TF-IDF | Converting email text into numerical features |
| Flask | Web application framework |
| HTML | Application structure |
| CSS | Application styling |
| Joblib | Saving and loading the trained model |
| Matplotlib | Data visualisation |
| Seaborn | Statistical visualisation |

## Machine Learning Approach

The project uses supervised machine learning.

The main stages are:

1. **Data collection:** Obtain labelled email messages containing spam and legitimate examples.
2. **Data preprocessing:** Handle missing values, combine email subjects and message bodies, and remove duplicate records.
3. **Feature extraction:** Apply Term Frequency–Inverse Document Frequency (TF-IDF) to convert email text into numerical features.
4. **Model training:** Train and compare three classification algorithms:
   - Multinomial Naive Bayes
   - Complement Naive Bayes
   - Logistic Regression
5. **Model selection:** Select the model based on its validation performance, with particular attention to spam F1-score.
6. **Testing:** Evaluate the selected model using a separate test dataset.
7. **Deployment:** Integrate the trained model into a Flask web application.

## Dataset

The primary dataset used for model development is the Enron-Spam email dataset.

After preprocessing, the working dataset contained:

- Total emails: 30,462
- Ham emails: 15,910
- Spam emails: 14,552

The dataset was divided into training, validation and testing subsets using a stratified split:

- Training: 70%
- Validation: 15%
- Testing: 15%

A separate SpamAssassin email collection was also used to examine how the Enron-trained model performed on emails from a different dataset.

**Important:** The original datasets are not included in this GitHub repository. They must be obtained separately and placed in the appropriate local directories before running the preparation and evaluation scripts.

## Model Evaluation

### Enron test dataset

Logistic Regression was selected as the best-performing model based on validation spam F1-score.

Its final performance on the held-out Enron test dataset was:

| Metric | Result |
|---|---:|
| Accuracy | 99.02% |
| Spam Precision | 98.37% |
| Spam Recall | 99.59% |
| Spam F1-score | 98.98% |

Confusion matrix:

| | Predicted Ham | Predicted Spam |
|---|---:|---:|
| Actual Ham | 2,351 | 36 |
| Actual Spam | 9 | 2,174 |

### Independent SpamAssassin evaluation

The Enron-trained model was also evaluated on a separate SpamAssassin collection.

| Metric | Result |
|---|---:|
| Accuracy | 28.81% |
| Ham Recall | 15.33% |
| Spam Recall | 97.99% |
| Ham False Positive Rate | 84.67% |

This evaluation indicates that the model does not generalise reliably to this separate dataset in its current form.

The difference in performance highlights the importance of testing machine learning systems on data from different sources. Differences in email characteristics, vocabulary, data representation and preprocessing may contribute to this performance gap.

**These results should not be interpreted as evidence that the application is ready for real-world email filtering.**

## Application Features

The Flask web application provides:

- A text area for entering or pasting email messages.
- Automatic classification of submitted messages.
- Spam or legitimate email results.
- Prediction probabilities for both classes.
- A simple, responsive user interface.

## Project Structure

```text
email-spam-detection-project/
│
├── app.py
├── prepare_enron.py
├── train_enron_model.py
├── train_model.py
├── test_enron_model.py
├── evaluate_spamassassin.py
├── inspect_enron.py
├── enron_model_comparison.csv
├── requirements.txt
├── README.md
├── .gitignore
│
├── templates/
│   └── index.html
│
└── static/
    └── style.css
```

### Files generated or obtained locally

The following files and folders are required for the complete workflow but are not included in the GitHub repository:

```text
dataset/
├── enron_spam_data.csv
├── enron_cleaned.csv
├── spam/
└── easy_ham/

enron_spam_model.pkl
```

- `enron_spam_data.csv`: Original Enron-Spam dataset.
- `enron_cleaned.csv`: Preprocessed dataset generated by `prepare_enron.py`.
- `spam/` and `easy_ham/`: SpamAssassin email collections used for independent evaluation.
- `enron_spam_model.pkl`: Trained model generated by `train_enron_model.py`.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/CodedJaja/email-spam-detection-project.git
```

### 2. Navigate into the project directory

```bash
cd email-spam-detection-project
```

### 3. Create a virtual environment

```bash
python3 -m venv venv
```

### 4. Activate the virtual environment

For macOS and Linux:

```bash
source venv/bin/activate
```

### 5. Install project dependencies

```bash
pip install -r requirements.txt
```

### 6. Prepare the dataset

Obtain the original Enron-Spam CSV dataset and place it in:

```text
dataset/enron_spam_data.csv
```

Run the preparation script:

```bash
python3 prepare_enron.py
```

This generates the cleaned dataset:

```text
dataset/enron_cleaned.csv
```

### 7. Train the machine learning model

```bash
python3 train_enron_model.py
```

This trains and compares the classification algorithms, evaluates the selected model and saves the trained pipeline as:

```text
enron_spam_model.pkl
```

It also generates the model comparison results.

### 8. Run the web application

```bash
python3 app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000
```

**Note:** The application requires the trained model file to exist in the project root before it can run. The SpamAssassin evaluation also requires its email folders to be available locally.

## Testing the Application

1. Start the Flask application.
2. Open the application in your browser.
3. Paste an email message into the text area.
4. Click **Analyse Email**.
5. Review the classification result and prediction probabilities.

The application classifies the submitted text using the saved machine learning pipeline.

## Limitations and Future Improvements

The current implementation has several limitations:

- The training dataset contains historical email messages.
- The model's performance differs significantly across datasets.
- The system does not connect directly to a user's email account.
- Prediction probabilities are model estimates and are not guarantees.
- The model does not independently verify the sender's identity or whether a message is genuinely safe.

Future improvements may include:

- Improving generalisation across different email datasets.
- Incorporating more recent and diverse email samples.
- Reducing false-positive classifications.
- Improving text preprocessing and feature extraction.
- Exploring additional machine learning algorithms.
- Introducing more advanced phishing and malicious-link detection.
- Developing integration with email platforms.

## Author

**Project:** Design and Implementation of a Machine Learning-Based Email Spam Detection System

**Repository:** [Email Spam Detection System](https://github.com/CodedJaja/email-spam-detection-project)

---

*This project was developed for academic and educational purposes as an exploration of machine learning applications in cybersecurity.*