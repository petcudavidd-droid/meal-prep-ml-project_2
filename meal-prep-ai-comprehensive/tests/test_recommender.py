import pandas as pd
from src.recommender import score_meals, create_grocery_list

def test_score_meals_returns_results():
    df = pd.DataFrame({
        "meal_name": ["A", "B"],
        "calories": [400, 700],
        "protein_g": [35, 15],
        "prep_time_min": [15, 40],
        "cost_usd": [5.0, 10.0],
        "diet_label": ["high-protein", "vegan"],
        "meal_type": ["lunch", "dinner"],
        "ingredients": ["chicken,rice", "tofu,rice"]
    })
    result = score_meals(df, "high-protein", 500, 20, 30, 7.0, "Any")
    assert len(result) > 0
    assert "score" in result.columns

def test_create_grocery_list():
    df = pd.DataFrame({"ingredients": ["chicken,rice", "rice,broccoli"]})
    grocery = create_grocery_list(df)
    assert "Ingredient" in grocery.columns
    assert "Count" in grocery.columns
