import pandas as pd

def score_meals(
    meals_df: pd.DataFrame,
    diet_goal: str,
    max_calories: int,
    min_protein: int,
    max_prep_time: int,
    max_cost: float,
    meal_type: str = "Any",
):
    filtered = meals_df.copy()

    if meal_type != "Any":
        filtered = filtered[filtered["meal_type"].str.lower() == meal_type.lower()]

    # Hard filters first
    filtered = filtered[
        (filtered["calories"] <= max_calories)
        & (filtered["protein_g"] >= min_protein)
        & (filtered["prep_time_min"] <= max_prep_time)
        & (filtered["cost_usd"] <= max_cost)
    ]

    if filtered.empty:
        # If filters are too strict, score all meals instead of returning nothing.
        filtered = meals_df.copy()
        if meal_type != "Any":
            filtered = filtered[filtered["meal_type"].str.lower() == meal_type.lower()]

    filtered = filtered.copy()

    # Scoring: smaller is better for calories/time/cost, bigger is better for protein.
    filtered["goal_match"] = (filtered["diet_label"].str.lower() == diet_goal.lower()).astype(int)
    filtered["score"] = (
        filtered["goal_match"] * 50
        + (filtered["protein_g"] / max(min_protein, 1)) * 20
        + (1 - (filtered["calories"] / max(max_calories, 1))).clip(lower=-1, upper=1) * 10
        + (1 - (filtered["prep_time_min"] / max(max_prep_time, 1))).clip(lower=-1, upper=1) * 10
        + (1 - (filtered["cost_usd"] / max(max_cost, 1))).clip(lower=-1, upper=1) * 10
    )

    return filtered.sort_values("score", ascending=False)

def create_grocery_list(recommended_meals: pd.DataFrame):
    items = []
    for ingredients in recommended_meals["ingredients"].dropna():
        items.extend([item.strip().title() for item in str(ingredients).split(",")])
    grocery = pd.Series(items).value_counts().reset_index()
    grocery.columns = ["Ingredient", "Count"]
    return grocery
