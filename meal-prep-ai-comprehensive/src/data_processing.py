import pandas as pd
from .config import RAW_DATA_PATH, PROCESSED_DATA_PATH

def load_raw_data(path=RAW_DATA_PATH):
    return pd.read_csv(path)

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.drop_duplicates()
    for col in ["meal_name", "diet_label", "meal_type", "cuisine", "ingredients"]:
        df[col] = df[col].astype(str).str.strip()
    numeric_cols = ["calories", "protein_g", "carbs_g", "fat_g", "prep_time_min", "cost_usd"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna()
    return df

def save_processed_data(df: pd.DataFrame, path=PROCESSED_DATA_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)

def build_processed_dataset():
    df = load_raw_data()
    cleaned = clean_data(df)
    save_processed_data(cleaned)
    return cleaned

if __name__ == "__main__":
    data = build_processed_dataset()
    print(f"Processed dataset saved with {len(data)} meals.")
