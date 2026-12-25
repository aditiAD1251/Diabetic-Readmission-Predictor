# Diabetic Patient 30-Day Readmission Predictor

A Streamlit application that trains a Logistic Regression model on a synthetically generated dataset and predicts 30-day readmission risk from entered patient details.

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository and upload `app.py` and `requirements.txt`.
2. Open https://share.streamlit.io/ and sign in with GitHub.
3. Select **Create app**, choose your repository, branch, and `app.py`.
4. Deploy. Streamlit will provide a public URL that can be opened from other devices.
5. Keep the repository public if you want the simplest public deployment workflow.

The app generates its synthetic dataset and trains the model automatically when it starts. No notebook, CSV, or pre-trained model file is required by visitors.

## Important limitation

This project uses a synthetic dataset. Its predictions and evaluation metrics are for an academic demonstration only and are not clinically validated. Do not use it to make real patient-care decisions.
