# Meal Prep AI Project Report

## Project Summary
Meal Prep AI is a machine learning project that helps users plan meals based on nutrition goals, time limits, budget, and diet preference. The project includes a dataset, ML training pipeline, interactive Streamlit UI, recommendation system, and grocery list generator.

## Problem Statement
Meal planning can be time-consuming. Users often want meals that match calorie goals, protein needs, budget limits, and available preparation time. This project uses machine learning and rule-based recommendation scoring to make meal prep easier.

## Dataset
The dataset contains meal information including:
- Meal name
- Calories
- Protein, carbs, and fat
- Preparation time
- Cost
- Diet category
- Meal type
- Cuisine
- Ingredients

## Machine Learning
The model predicts diet category from meal nutrition and metadata.

Features:
- Calories
- Protein
- Carbs
- Fat
- Prep time
- Cost
- Meal type
- Cuisine

Target:
- Diet label

Algorithm:
- RandomForestClassifier

## UI Features
The Streamlit app includes:
1. Dashboard with dataset statistics
2. Diet category predictor
3. Personalized meal recommender
4. Grocery list generator

## How to Improve Further
Possible future improvements:
- Add a larger real-world dataset
- Add user accounts
- Add weekly calendar planning
- Add cloud deployment
- Add barcode scanning or food API integration
