import joblib
import pandas as pd
from .config import MODEL_PATH

def load_model(path=MODEL_PATH):
    if not path.exists():
        raise FileNotFoundError(
            "Model file was not found. Run this first: python -m src.train_model"
        )
    return joblib.load(path)

def predict_diet_type(calories, protein_g, carbs_g, fat_g, prep_time_min, cost_usd, meal_type, cuisine):
    model = load_model()
    sample = pd.DataFrame([{
        "calories": calories,
        "protein_g": protein_g,
        "carbs_g": carbs_g,
        "fat_g": fat_g,
        "prep_time_min": prep_time_min,
        "cost_usd": cost_usd,
        "meal_type": meal_type,
        "cuisine": cuisine,
    }])
    prediction = model.predict(sample)[0]
    probabilities = None
    if hasattr(model.named_steps["model"], "predict_proba"):
        proba = model.predict_proba(sample)[0]
        classes = model.named_steps["model"].classes_
        probabilities = dict(zip(classes, proba))
    return prediction, probabilities
