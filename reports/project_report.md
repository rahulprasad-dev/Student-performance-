# Mini Project Report: Student Performance Prediction Using Machine Learning

## Abstract
This project demonstrates supervised machine learning by estimating an exam score from study hours, attendance, previous performance, sleep, assignment completion, internet access and classroom participation. Two regression algorithms—Linear Regression and Random Forest Regression—are trained and evaluated. The model with the lower Mean Absolute Error (MAE) on a held-out test set is saved and used by a Streamlit application. The demonstration dataset is synthetic and is intended only for learning the machine-learning workflow.

## 1. Introduction
Machine learning enables computers to learn patterns from examples and use those patterns to make predictions. Regression is a supervised-learning task in which the target is a numerical value. In this project, the numerical target is an estimated exam score between 0 and 100.

## 2. Problem statement
Build a simple application that accepts student learning indicators and predicts an estimated exam score using a trained regression model.

## 3. Objectives
- Understand supervised learning and regression.
- Prepare a dataset and separate features from the target.
- Train two regression algorithms.
- Evaluate model performance using standard regression metrics.
- Deploy a basic interactive prediction interface.

## 4. Tools and technologies
- Language: Python
- Data handling: pandas and NumPy
- Machine learning: scikit-learn
- Model persistence: joblib
- User interface: Streamlit

## 5. Dataset description
The project contains 700 generated examples. Seven columns are model inputs and `exam_score` is the target. The data is generated using a transparent formula with random variation; therefore, it is not evidence of real-world educational relationships. See the main README for the feature definitions.

## 6. Methodology
The CSV is loaded into a pandas DataFrame. The seven input columns form the feature matrix (X), while exam_score forms the target vector (y). The data is split into 80% training and 20% testing with a fixed random seed. Linear Regression and Random Forest Regression are trained on the same training subset. Predictions on the test subset are evaluated using MAE, RMSE and R². The model with the lower MAE is saved using joblib. The Streamlit application loads this model and displays a score estimate for user-entered values.

## 7. Algorithms
### Linear Regression
Linear Regression estimates a numerical target using a weighted combination of input features. It is a useful baseline because it is comparatively simple and interpretable.

### Random Forest Regression
Random Forest is an ensemble method. It trains multiple decision trees on varied samples and combines their predictions. It can learn non-linear patterns and interactions between input variables.

## 8. Evaluation
After running `python train_model.py`, the exact test metrics for the generated dataset are written to `metrics.json`. MAE and RMSE are error measures where lower values indicate better predictions. R² compares the model with a baseline that predicts the mean target. Report the values from that file in a project presentation; do not assume that synthetic-data metrics will transfer to real students.

## 9. Result
The application accepts student indicators and outputs a predicted score and a broad descriptive band. The selected model name and test metrics are recorded by the training script.

## 10. Limitations and ethical considerations
- The dataset is synthetic and does not represent a real institution or student population.
- Important factors are omitted, so predictions can be inaccurate.
- A model trained on synthetic data cannot establish causal relationships.
- Student predictions are sensitive. Real deployment would require consent, privacy safeguards, validation, fairness testing and human oversight.
- The output must not be used to decide grades, admissions, scholarships or disciplinary action.

## 11. Future scope
The project can be extended with a vetted real-world dataset, exploratory visualizations, cross-validation, hyperparameter tuning, model explainability, fairness analysis and a secure database-backed application.

## 12. Conclusion
This mini-project covers the full basic supervised-learning pipeline: dataset preparation, train-test split, model training, evaluation, model saving and interactive inference. It provides a practical foundation for learning regression and deploying a small machine-learning application.
