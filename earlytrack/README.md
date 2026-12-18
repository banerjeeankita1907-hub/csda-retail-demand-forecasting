# EarlyTrack

Student Academic Risk Prediction and Early-Warning System — CSDA Capstone II demonstration.

## Run locally

Install `requirements.txt`, then run the Streamlit app. Render runs it as a public web service.

## Data provenance and limitations

This application generates 1,500 synthetic records at startup and trains Logistic Regression and Random Forest classifiers on a stratified 80/20 split. No actual student records are used. Metrics apply only to this synthetic hold-out experiment. Model scores are uncalibrated and are not probabilities of failure. The app is for educational demonstration only and must not be used for grading, ranking, admissions, scholarships, discipline, or any other consequential decisions. Human oversight is essential. Do not upload personally identifiable or sensitive student data.
