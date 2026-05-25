import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.config import MODEL_PATH, PROCESSED_DATA_PATH, RAW_DATA_PATH
from src.data_processing import build_processed_dataset
from src.recommender import score_meals, create_grocery_list
from src.train_model import train_model

st.set_page_config(
    page_title="Meal Prep AI",
    page_icon="🍱",
    layout="wide",
)

st.title("🍱 Meal Prep AI: Smart Meal Planning System")
st.caption("A Machine Learning project that predicts diet categories and recommends meal prep options.")

# Ensure data/model are ready
if not PROCESSED_DATA_PATH.exists():
    build_processed_dataset()

if not MODEL_PATH.exists():
    with st.spinner("Training model for first run..."):
        train_model()

meals_df = pd.read_csv(PROCESSED_DATA_PATH)
model = joblib.load(MODEL_PATH)

tab1, tab2, tab3, tab4 = st.tabs([
    "🏠 Dashboard",
    "🤖 ML Predictor",
    "🥗 Meal Recommender",
    "🛒 Grocery List",
])

with tab1:
    st.subheader("Project Dashboard")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Meals in Dataset", len(meals_df))
    col2.metric("Diet Categories", meals_df["diet_label"].nunique())
    col3.metric("Average Calories", round(meals_df["calories"].mean()))
    col4.metric("Average Prep Time", f"{round(meals_df['prep_time_min'].mean())} min")

    st.write("### Dataset Preview")
    st.dataframe(meals_df, use_container_width=True)

    st.write("### Diet Category Counts")
    st.bar_chart(meals_df["diet_label"].value_counts())

    metrics_file = MODEL_PATH.parent / "metrics.json"
    if metrics_file.exists():
        metrics = json.loads(metrics_file.read_text())
        st.write("### Model Metrics")
        st.json({
            "accuracy": metrics.get("accuracy"),
            "rows": metrics.get("rows"),
            "classes": metrics.get("classes"),
        })

with tab2:
    st.subheader("Predict a Diet Category")

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        calories = st.slider("Calories", 200, 900, 500)
        protein = st.slider("Protein (g)", 5, 70, 30)
        carbs = st.slider("Carbs (g)", 0, 100, 45)
    with col_b:
        fat = st.slider("Fat (g)", 0, 60, 18)
        prep_time = st.slider("Prep Time (minutes)", 5, 60, 20)
        cost = st.slider("Cost ($)", 2.0, 15.0, 6.0, step=0.25)
    with col_c:
        meal_type = st.selectbox("Meal Type", sorted(meals_df["meal_type"].unique()))
        cuisine = st.selectbox("Cuisine", sorted(meals_df["cuisine"].unique()))

    sample = pd.DataFrame([{
        "calories": calories,
        "protein_g": protein,
        "carbs_g": carbs,
        "fat_g": fat,
        "prep_time_min": prep_time,
        "cost_usd": cost,
        "meal_type": meal_type,
        "cuisine": cuisine,
    }])

    if st.button("Predict Diet Category", type="primary"):
        pred = model.predict(sample)[0]
        st.success(f"Recommended category: **{pred}**")

        if hasattr(model.named_steps["model"], "predict_proba"):
            probabilities = model.predict_proba(sample)[0]
            classes = model.named_steps["model"].classes_
            proba_df = pd.DataFrame({
                "Diet Category": classes,
                "Probability": probabilities,
            }).sort_values("Probability", ascending=False)
            st.write("### Prediction Confidence")
            st.dataframe(proba_df, use_container_width=True)
            st.bar_chart(proba_df.set_index("Diet Category"))

with tab3:
    st.subheader("Personalized Meal Recommendations")

    col1, col2, col3 = st.columns(3)
    with col1:
        diet_goal = st.selectbox("Diet Goal", sorted(meals_df["diet_label"].unique()))
        selected_meal_type = st.selectbox("Meal Type Filter", ["Any"] + sorted(meals_df["meal_type"].unique()))
    with col2:
        max_calories = st.slider("Maximum Calories", 250, 900, 600)
        min_protein = st.slider("Minimum Protein (g)", 5, 60, 25)
    with col3:
        max_prep = st.slider("Maximum Prep Time", 5, 60, 30)
        max_cost = st.slider("Maximum Cost ($)", 2.0, 15.0, 8.0, step=0.25)

    recommendations = score_meals(
        meals_df,
        diet_goal=diet_goal,
        max_calories=max_calories,
        min_protein=min_protein,
        max_prep_time=max_prep,
        max_cost=max_cost,
        meal_type=selected_meal_type,
    ).head(7)

    st.write("### Top Recommended Meals")
    st.dataframe(
        recommendations[[
            "meal_name",
            "diet_label",
            "meal_type",
            "cuisine",
            "calories",
            "protein_g",
            "prep_time_min",
            "cost_usd",
            "score",
        ]],
        use_container_width=True,
    )

    st.write("### Best Match")
    if not recommendations.empty:
        best = recommendations.iloc[0]
        st.info(
            f"**{best['meal_name']}** is your best match: "
            f"{best['calories']} calories, {best['protein_g']}g protein, "
            f"{best['prep_time_min']} minutes, ${best['cost_usd']:.2f}."
        )

with tab4:
    st.subheader("Grocery List Generator")
    st.write("Pick meals and automatically generate a grocery list.")

    selected = st.multiselect(
        "Choose meals",
        options=meals_df["meal_name"].tolist(),
        default=meals_df["meal_name"].head(3).tolist(),
    )

    selected_df = meals_df[meals_df["meal_name"].isin(selected)]
    st.write("### Selected Meals")
    st.dataframe(selected_df[["meal_name", "ingredients"]], use_container_width=True)

    if not selected_df.empty:
        grocery = create_grocery_list(selected_df)
        st.write("### Grocery List")
        st.dataframe(grocery, use_container_width=True)
        csv = grocery.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Grocery List CSV",
            data=csv,
            file_name="grocery_list.csv",
            mime="text/csv",
        )
