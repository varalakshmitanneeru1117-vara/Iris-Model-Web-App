# Iris-Model-Web-App
Iris Flower Prediction Web App using Machine Learning and Gradio
# Iris Flower Prediction Web App

## Project Overview
This project is part of my AI/ML internship. It uses a Machine Learning model to predict the species of an Iris flower based on four measurements.

The application is built using Python and Gradio.

## Features
- Predicts Iris flower species.
- Uses a Decision Tree Classifier.
- Interactive web interface using Gradio.
- Validates user input.
- Displays prediction results.

## Technologies Used
- Python
- Scikit-learn
- Gradio
- Pandas
- Joblib
- Google Colab

## Model Card

### Model Details
- **Model:** Decision Tree Classifier
- **Dataset:** Iris Dataset
- **Task:** Classification
- **Output:** Setosa, Versicolor, or Virginica

### Intended Use
This model is intended for educational purposes and demonstrates a basic machine learning prediction web application.

### Limitations
- Trained on the small Iris dataset.
- Predictions depend on the accuracy of the entered measurements.
- Not intended for professional botanical or scientific decisions.

### Input Features
1. Sepal Length (cm)
2. Sepal Width (cm)
3. Petal Length (cm)
4. Petal Width (cm)

### Output
The predicted Iris flower species.

## Project Files
- `app.py` – Gradio web application.
- `train_model.py` – Model training code.
- `iris_model.joblib` – Saved trained model.
- `requirements.txt` – Required Python libraries.
- `Iris_Model_Web_App.ipynb` – Google Colab notebook.
- `screenshots/` – Application screenshots.

## How to Run

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python app.py
```

## Author
AI/ML Internship Project
