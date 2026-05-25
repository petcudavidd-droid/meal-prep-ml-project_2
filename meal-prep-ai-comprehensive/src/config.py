from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "meals.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "meals_processed.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "meal_recommender_pipeline.joblib"

NUMERIC_FEATURES = [
    "calories",
    "protein_g",
    "carbs_g",
    "fat_g",
    "prep_time_min",
    "cost_usd",
]

CATEGORICAL_FEATURES = [
    "meal_type",
    "cuisine",
]

TARGET = "diet_label"
