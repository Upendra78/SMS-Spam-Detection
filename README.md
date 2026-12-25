# SMS Spam Detection

A machine learning application that classifies SMS messages as **Spam** or **Legitimate** using Natural Language Processing (NLP) and a TF-IDF + Linear Support Vector Classifier (LinearSVC) pipeline.

## Overview

SMS spam messages can contain fraudulent offers, unwanted advertisements, and misleading links. This project explores text classification techniques to identify potentially unwanted messages.

The project includes:
- Exploratory data analysis and text preprocessing.
- TF-IDF feature extraction.
- Comparison of multiple machine learning classifiers.
- Model evaluation using classification metrics.
- A Streamlit application for interactive predictions.

## Features

- Enter an SMS message and classify it.
- Detect spam and legitimate messages.
- Display prediction results through a Streamlit interface.
- Clear the input and analyze another message.
- Use a saved machine learning pipeline for inference.

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Application interface | Streamlit |
| Text representation | TF-IDF |
| Classification model | LinearSVC |
| Machine learning | Scikit-learn |
| Model serialization | Joblib |
| Data analysis | Pandas, NumPy |
| Development environment | Jupyter Notebook |

## Dataset

The project uses an SMS spam classification dataset originally obtained from Kaggle.

The dataset is not included in this repository because its original source and redistribution license have not been verified.

To run the notebook:
1. Obtain the dataset from its original source.
2. Place the CSV file at `data/spam.csv`.
3. Run the notebook for model experimentation.

## Model Workflow

1. Load and inspect the SMS dataset.
2. Clean and preprocess message text.
3. Split the dataset into training and testing subsets.
4. Convert text into numerical features using TF-IDF.
5. Train and compare machine learning classifiers.
6. Select the final classifier using an appropriate validation strategy.
7. Evaluate the selected model on held-out test data.
8. Save the complete preprocessing and classification pipeline.
9. Load the pipeline in the Streamlit application.

## Project Structure

```text
sms_spam_detection/
├── app.py
├── sms_spam_pipeline.joblib
├── requirements.txt
├── README.md
├── .gitignore
└── notebooks/
    └── SMS_Spam_Detection.ipynb
```

The dataset is excluded from the repository and must be added locally at `data/spam.csv` if you want to rerun the notebook.

## Installation and Setup

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd sms_spam_detection
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## Model Information

The deployed application uses a saved Scikit-learn Pipeline containing:

- **TF-IDF Vectorizer:** Converts SMS text into numerical feature vectors.
- **LinearSVC:** Classifies the resulting feature vectors into spam or legitimate categories.

The complete pipeline is loaded using Joblib, ensuring that the same fitted text transformation is applied during inference.

## Evaluation

The notebook compares multiple classification algorithms using metrics such as:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

Final held-out test metrics will be documented after model selection is performed without using the test set to select the best classifier.

## Limitations

- The model is trained on a particular SMS dataset and may not generalize to every messaging style.
- Unseen slang, languages, abbreviations, and evolving spam patterns may affect predictions.
- False positives and false negatives are possible.
- This project is an educational machine learning application, not a production-grade messaging security system.

## Future Improvements

- Evaluate generalization on an independent SMS dataset.
- Improve model selection and hyperparameter tuning.
- Add more diverse and recent SMS examples.
- Explore model explainability.
- Deploy the application to a public hosting platform.

## Author

**Upendra Kumar Maurya**

Computer Science and Engineering | AI/ML and Full-Stack Development

- GitHub: https://github.com/Upendra78

---

## Live Demo
Try the application: https://sms-spam-detector-u.streamlit.app/
The application uses a trained machine learning pipeline to classify SMS messages as spam or legitimate.

*This project was developed for learning and demonstrating NLP-based machine learning classification.*