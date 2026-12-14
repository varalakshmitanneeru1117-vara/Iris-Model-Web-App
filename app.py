
import gradio as gr
import joblib
import numpy as np

# Load saved model
saved_data = joblib.load("iris_model.joblib")
model = saved_data["model"]
target_names = saved_data["target_names"]

def predict_iris(sepal_length, sepal_width, petal_length, petal_width):

    # Check for empty inputs
    values = [
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]

    if any(value is None for value in values):
        return "Please enter all four flower measurements."

    # Check numeric and valid inputs
    try:
        values = [float(value) for value in values]
    except (ValueError, TypeError):
        return "Invalid input. Please enter numeric measurements."

    if not all(np.isfinite(values)):
        return "Invalid input. Please enter finite numbers."

    # Check reasonable Iris measurement ranges
    limits = [
        (4.3, 7.9),
        (2.0, 4.4),
        (1.0, 6.9),
        (0.1, 2.5)
    ]

    for value, (minimum, maximum) in zip(values, limits):
        if value < minimum or value > maximum:
            return (
                f"Invalid measurement: values must be between "
                f"{minimum} and {maximum}."
            )

    # Make prediction
    prediction = model.predict([values])[0]
    species = target_names[prediction]

    return f"Predicted Iris Flower: {species.title()}"

# Create Gradio interface
demo = gr.Interface(
    fn=predict_iris,
    inputs=[
        gr.Number(label="Sepal Length (cm)", value=5.1),
        gr.Number(label="Sepal Width (cm)", value=3.5),
        gr.Number(label="Petal Length (cm)", value=1.4),
        gr.Number(label="Petal Width (cm)", value=0.2)
    ],
    outputs=gr.Textbox(label="Prediction"),
    title="Iris Flower Prediction App",
    description=(
        "Enter the four flower measurements to predict "
        "the Iris species."
    )
)

if __name__ == "__main__":
    demo.launch(share=True)
