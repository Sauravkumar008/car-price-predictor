# 🚗 Used Car Price Prediction (Python, Scikit-learn, Streamlit)

This is an end-to-end data science project that predicts the price of used Audi cars. The project covers the entire workflow from data cleaning and exploratory data analysis (EDA) to machine learning model training and deployment as an interactive web app.

## 🚀 Features

* **Exploratory Data Analysis (EDA):** In-depth analysis of correlations between features (like `year`, `mileage`) and `price`.
* **Machine Learning Model:** Compares a baseline `LinearRegression` (MAE: £2638) with an optimized `RandomForestRegressor` (MAE: £1526).
* **Interactive Web App:** A web application built with Streamlit that allows users to input car features and get a live price prediction.

## 💻 Tech Stack

* **Python**
* **Pandas:** For data cleaning and manipulation.
* **Scikit-learn (sklearn):** For building and evaluating machine learning models (`LinearRegression`, `RandomForestRegressor`, `Pipeline`, `StandardScaler`).
* **Streamlit:** For building and deploying the interactive web app.
* **Joblib / Pickle:** For saving and loading the trained model and data.

## 📂 File Structure

* `analysis_uk_car.ipynb`: The Jupyter Notebook containing all steps from EDA to model comparison.
* `app.py`: The Streamlit web application.
* `car_price_model.joblib`: The saved (trained) Random Forest model.
* `app_data.pkl`: Saved Python objects (lists of models, columns) needed for the app.
* `audi.csv`: The raw dataset used for training.

## 🏃 How to Run the App Locally

1.  Clone the repository.
2.  Install the required libraries:
    ```bash
    pip install streamlit pandas scikit-learn
    ```
3.  Run the Streamlit app from your terminal:
    ```bash
    streamlit run app.py
    ```