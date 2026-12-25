# Diabetic Patient 30-Day Readmission Prediction

## 1. Project Overview

This project uses Machine Learning and Logistic Regression to predict whether a diabetic patient is likely to be readmitted to the hospital within 30 days after discharge.

The model is trained and evaluated using a synthetically generated dataset. A Streamlit web application provides an interactive interface where users can enter patient details and receive a prediction.

## 2. Objectives

- Generate a synthetic diabetic patient dataset.
- Develop a binary classification model using Logistic Regression.
- Predict hospital readmission within 30 days.
- Evaluate the model using classification metrics.
- Deploy the model using Streamlit.

## 3. Technologies Used

- Python
- Google Colab
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Logistic Regression
- Streamlit
- Joblib
- Cloudflare Tunnel
- GitHub

## 4. Dataset Description

The dataset contains **2,000 synthetic patient records and 16 columns**, including the target variable.

### Input Features

| Feature | Description |
|---|---|
| age | Age of the patient |
| gender | Gender of the patient |
| time_in_hospital | Number of days spent in hospital |
| num_lab_procedures | Number of laboratory procedures |
| num_procedures | Number of medical procedures |
| num_medications | Number of medications |
| number_outpatient | Number of outpatient visits |
| number_emergency | Number of emergency visits |
| number_inpatient | Number of inpatient visits |
| number_diagnoses | Number of diagnoses |
| hba1c_result | HbA1c test result |
| max_glu_serum | Maximum serum glucose category |
| insulin | Insulin treatment status |
| change_in_med | Change in medication |
| diabetes_med | Diabetes medication status |

### Target Variable

`readmitted_30d`

- **0:** Not readmitted within 30 days.
- **1:** Readmitted within 30 days.

All records are synthetically generated. No real patient information is used.

## 5. Project Methodology

1. **Dataset Generation:** Generate 2,000 synthetic patient records using NumPy and Pandas.
2. **Target Generation:** Assign readmission labels using a weighted risk score and random noise.
3. **Data Preprocessing:** Standardize numerical features and encode categorical features using One-Hot Encoding.
4. **Data Splitting:** Divide the dataset into 80% training data and 20% testing data using stratified splitting.
5. **Model Training:** Train a Logistic Regression classification model.
6. **Model Evaluation:** Evaluate predictions using accuracy, precision, recall, F1-score, ROC-AUC and a confusion matrix.
7. **Model Saving:** Save the trained pipeline using Joblib.
8. **Deployment:** Develop a Streamlit application and expose it through a Cloudflare Tunnel for testing.

## 6. Model Performance

The following results were recorded in the Google Colab notebook.

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 94.50% |
| Precision | 92.94% |
| Recall | 94.05% |
| F1-Score | 93.49% |
| ROC-AUC | 0.9898 |

### Training and Testing Split

- Training records: 1,600 (80%)
- Testing records: 400 (20%)

### Result

The model achieved an accuracy of 94.50% on the synthetic testing dataset, correctly classifying 378 out of 400 records.

The results demonstrate that the model can learn the patterns used to generate the synthetic readmission labels.

## 7. Project Workflow

1. Synthetic Dataset Generation
2. Data Preprocessing
3. Feature Encoding and Scaling
4. Train-Test Split
5. Logistic Regression Training
6. Model Evaluation
7. Model Saving
8. Streamlit Deployment
9. Readmission Prediction

## 8. Streamlit Application

The Streamlit application provides an interactive interface for entering patient information and predicting 30-day hospital readmission.

The application uses the trained Logistic Regression pipeline to generate a prediction and readmission probability.

The notebook uses Cloudflare Tunnel to create a temporary public URL for testing the application.

## 9. Project Files

```text
Diabetic-Readmission-Prediction/
│
├── Diabetic_Readmission_Logistic_Regression(1).ipynb
├── synthetic_diabetic_readmission.csv
├── diabetic_readmission_model.pkl
├── app.py
└── README.md
```

The notebook generates the dataset, trained model and Streamlit application files.

## 10. How to Run the Project

### Using Google Colab

1. Open the `.ipynb` notebook in Google Colab.
2. Run all cells in sequence.
3. Generate the synthetic dataset.
4. Train and evaluate the Logistic Regression model.
5. Run the Streamlit application.
6. Open the generated Cloudflare public URL.

### Using a Local Computer

Install the required libraries:

```bash
pip install streamlit pandas numpy scikit-learn joblib
```

Ensure the required model and dataset files are available, then run:

```bash
streamlit run app.py
```

## 11. Team Members and Contributions

| Sr. No. | Name | Roll Number | Contribution |
|---|---|---|---|
| 1 | Aditi Pawar | AD3270 | Dataset generation, model development, coding and Streamlit deployment |
| 2 | Sejal Kadam | AD3205 | Dataset analysis and preprocessing |
| 3 | Tanvi Pharade | AD3273 | Model evaluation and result analysis |
| 4 | Gunja N Patle | AD3269 | PowerPoint presentation preparation |
| 5 | Minakshi Khamkar | AD3215 | Project report and documentation |

## 12. Limitations

- The model is trained entirely on synthetic data.
- The readmission labels are generated using predefined mathematical rules.
- High accuracy on synthetic data does not guarantee similar performance on real patients.
- The model has not been clinically validated.

## 13. Future Scope

- Train the model using appropriately authorized real-world datasets.
- Compare Logistic Regression with other classification algorithms.
- Improve feature selection and model performance.
- Deploy the application on a permanent hosting platform.

## 14. Conclusion

This project demonstrates the implementation of Logistic Regression for predicting 30-day hospital readmission among synthetic diabetic patient records. It covers dataset generation, preprocessing, model training, evaluation and interactive deployment.

The project is intended for educational purposes and not for clinical decision-making.

---

**Project Domain:** Data Analytics and Machine Learning

**Algorithm:** Logistic Regression

**Project Type:** Binary Classification

**Deployment:** Streamlit and Cloudflare Tunnel
