# Diabetic Patient 30-Day Readmission Prediction

**Subject:** Data Analytics  
**Algorithm:** Logistic Regression  
**Problem Type:** Binary Classification  
**Deployment:** Streamlit  
**Link:** https://diabetic-readmission-predictor-mjpkciwq2oq6vq6ux58s4a.streamlit.app/

## 1. Project Overview

The **Diabetic Patient 30-Day Readmission Prediction** project aims to develop a Machine Learning model that predicts whether a diabetic patient is likely to be readmitted to the hospital within 30 days after discharge.

The project uses Logistic Regression, a supervised Machine Learning classification algorithm, to analyze patient-related information and predict readmission risk.

A synthetically generated dataset is used to train and evaluate the model. An interactive Streamlit web application is also developed to allow users to enter patient details and obtain predictions.

This project demonstrates the practical application of Data Analytics and Machine Learning in the healthcare domain.

## 2. Objectives

- Generate a synthetic dataset containing diabetic patient information.
- Perform data preparation and preprocessing.
- Apply Logistic Regression for binary classification.
- Predict the possibility of hospital readmission within 30 days.
- Evaluate the model using different performance metrics.
- Develop an interactive web application using Streamlit.
- Deploy the application so it can be accessed through a public URL.

## 3. Technologies and Tools Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Google Colab | Model development and execution |
| Pandas | Data manipulation and analysis |
| NumPy | Synthetic data generation |
| Scikit-learn | Machine Learning and evaluation |
| Matplotlib | Data visualization |
| Seaborn | Graphical representation |
| Logistic Regression | Classification algorithm |
| Streamlit | Web application development |
| Joblib | Saving the trained model |
| GitHub | Project repository |
| Cloudflare Tunnel | Temporary public access from Colab |

## 4. Dataset Description

The project uses a synthetically generated dataset containing **2,000 patient records**.

The dataset consists of 15 input features and one target variable.

### Input Features

| Feature | Description |
|---|---|
| age | Age of the patient |
| gender | Gender of the patient |
| time_in_hospital | Number of days spent in hospital |
| num_lab_procedures | Number of laboratory procedures |
| num_procedures | Number of medical procedures |
| num_medications | Number of medications |
| number_outpatient | Previous outpatient visits |
| number_emergency | Previous emergency visits |
| number_inpatient | Previous inpatient visits |
| number_diagnoses | Number of diagnoses |
| hba1c_result | HbA1c test result |
| max_glu_serum | Maximum glucose serum result |
| insulin | Insulin dosage status |
| change_in_med | Whether medication was changed |
| diabetes_med | Whether diabetes medication was prescribed |

### Target Variable

`readmitted_30d`

- **0:** Patient is not readmitted within 30 days.
- **1:** Patient is readmitted within 30 days.

**Dataset Source:** Synthetically generated using Python, NumPy and Pandas. No real patient records are used.

## 5. Methodology

The project follows the steps below:

1. **Data Generation:** Generate 2,000 synthetic diabetic patient records.
2. **Data Analysis:** Examine the generated dataset and its features.
3. **Data Preprocessing:** Apply StandardScaler to numerical features and OneHotEncoder to categorical features.
4. **Feature and Target Separation:** Separate independent variables (X) and dependent variable (y).
5. **Train-Test Split:** Divide the dataset into 80% training data and 20% testing data.
6. **Model Training:** Train the Logistic Regression model using Scikit-learn.
7. **Model Evaluation:** Evaluate the model using accuracy, precision, recall, F1-score and ROC-AUC.
8. **Model Saving:** Save the trained pipeline using Joblib.
9. **Web Application:** Develop a Streamlit application for user input and prediction.
10. **Deployment:** Make the application accessible through a public URL.

## 6. Machine Learning Algorithm

### Logistic Regression

Logistic Regression is a supervised Machine Learning algorithm used for classification problems.

In this project, it is used to classify patients into two categories:

- Class 0 – Not readmitted within 30 days.
- Class 1 – Readmitted within 30 days.

The model takes patient details as input, processes the information and estimates the probability of readmission.

Based on the predicted class, the application displays whether the patient has a high or low predicted readmission risk.

## 7. Model Evaluation

The model is evaluated using the following performance metrics:

| Metric | Description |
|---|---|
| Accuracy | Measures the overall percentage of correct predictions |
| Precision | Measures how many predicted positive cases are actually positive |
| Recall | Measures how many actual positive cases are correctly identified |
| F1-Score | Combines precision and recall into one score |
| ROC-AUC | Measures the model's ability to distinguish between the two classes |

The notebook also includes visual evaluation techniques such as a confusion matrix and ROC curve.

The exact evaluation scores are calculated when the model is trained and tested.

## 8. Streamlit Web Application

A Streamlit application is developed to provide an interactive interface for predicting diabetic patient readmission risk.

### Features of the Application

- Patient age and gender input.
- Hospital stay information.
- Laboratory and medical procedure details.
- Previous hospital visit information.
- HbA1c and glucose test results.
- Insulin and medication information.
- Readmission risk prediction.
- Prediction probability display.

### Working of the Application

1. The user enters the patient's details.
2. The application collects the entered information.
3. The trained Logistic Regression pipeline processes the input.
4. The model predicts the readmission class and probability.
5. The application displays the prediction result.

The output is displayed as:

- **High Risk:** Predicted readmission within 30 days.
- **Low Risk:** No predicted readmission within 30 days.

## 9. Project File Structure

```text
Diabetic-Readmission-Prediction/
│
├── Diabetic_Readmission_Logistic_Regression.ipynb
├── app.py
├── requirements.txt
└── README.md
```

### File Description

- `Diabetic_Readmission_Logistic_Regression.ipynb` – Main notebook containing synthetic dataset generation, model training, evaluation and deployment code.
- `app.py` – Streamlit application containing the prediction interface and model functionality.
- `requirements.txt` – Contains the Python libraries required to execute the application.
- `README.md` – Contains project details, methodology, team contributions and execution instructions.

The application can automatically generate the synthetic dataset and train the model if the saved model file is not available.

## 10. Requirements

The project requires the following Python libraries:

```text
streamlit
pandas
numpy
scikit-learn
joblib
```

Install them using:

```bash
pip install -r requirements.txt
```

## 11. Team Members and Contributions

The following is a suggested division of responsibilities for the project team.

| Sr. No. | Name | Roll Number | Contribution |
|---|---|---|---|
| 1 | Aditi Pawar | AD3270 | Project development, Python coding, Logistic Regression implementation and Streamlit deployment |
| 2 | Sejal Kadam | AD3205 | Synthetic dataset generation, data understanding, data analysis and preprocessing |
| 3 | Tanvi Pharade | AD3273 | Model evaluation, performance metrics, result analysis and interpretation |
| 4 | Gunjan Patle | AD3269 | PowerPoint presentation preparation, project workflow explanation and presentation design |
| 5 | Minakshi Khamkar | AD3215 | Project report writing, documentation, methodology description and conclusion |

### Team Collaboration

All team members contributed to the planning, understanding and completion of the Data Analytics project. The responsibilities were divided to cover dataset preparation, model development, evaluation, presentation and documentation.

## 12. Limitations

- The dataset is synthetically generated and does not contain real patient information.
- The target variable is created using predefined mathematical rules and random noise.
- High performance on synthetic data does not guarantee similar performance on real-world healthcare data.
- The model has not been clinically validated.
- Predictions should not be used for actual medical decisions.

## 13. Future Scope

- Use appropriately authorized real-world healthcare datasets.
- Compare Logistic Regression with other Machine Learning algorithms.
- Improve feature selection and model performance.
- Include additional patient-related features.
- Deploy the application on a permanent hosting platform.
- Further improve the user interface and prediction functionality.

## 14. Conclusion

This project demonstrates the application of Data Analytics and Machine Learning in the healthcare domain.

By using synthetic diabetic patient data and Logistic Regression, the project predicts the possibility of hospital readmission within 30 days after discharge.

The project covers important stages of a Data Analytics workflow, including data generation, preprocessing, model development, evaluation, visualization and deployment.

The Streamlit application makes the prediction process interactive and easy to
