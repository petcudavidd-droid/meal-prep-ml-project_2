# 🍱 Meal Prep AI: Smart Meal Planning Machine Learning Project

A complete GitHub-ready Machine Learning project with an interactive UI.

This project predicts meal diet categories and recommends meal prep options based on user nutrition goals, budget, and available cooking time.

---

## ✅ What This Project Includes

- Machine Learning training pipeline
- Random Forest classification model
- Interactive Streamlit UI
- Meal recommendation engine
- Grocery list generator
- Clean project structure
- Sample dataset
- Unit tests
- GitHub Actions workflow
- Project report documentation

---

## 🧠 Project Idea

Meal Prep AI helps users choose meals based on:

- Calories
- Protein
- Carbs
- Fat
- Preparation time
- Cost
- Meal type
- Cuisine
- Diet goal

The app can recommend meals and create a grocery list from selected meals.

---

## 📁 Project Structure

```text
meal-prep-ai-comprehensive/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   │   └── meals.csv
│   └── processed/
│
├── docs/
│   └── PROJECT_REPORT.md
│
├── models/
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_processing.py
│   ├── predict.py
│   ├── recommender.py
│   └── train_model.py
│
├── tests/
│   └── test_recommender.py
│
├── .github/
│   └── workflows/
│       └── python-tests.yml
│
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🚀 How to Run the Project

### 1. Open the project folder

After downloading/extracting the project, open a terminal inside the folder.

### 2. Create a virtual environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Mac/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the model

```bash
python -m src.train_model
```

### 5. Run the UI

```bash
streamlit run app/app.py
```

A browser window should open with the Meal Prep AI app.

---

## 🧪 Run Tests

```bash
pytest
```

---

## 🌐 Upload to GitHub

1. Create a new repository on GitHub.
2. Name it something like:

```text
meal-prep-ai
```

3. Upload all files from this folder.
4. Commit with a message like:

```text
Initial commit: complete Meal Prep AI project
```

---

## 💡 Main Features

### Dashboard
Shows dataset size, diet categories, average calories, and charts.

### ML Predictor
Lets users enter nutrition values and predicts a diet category.

### Meal Recommender
Ranks meals based on:
- Diet goal
- Calories
- Protein
- Prep time
- Cost

### Grocery List Generator
Lets users choose meals and generates a grocery list automatically.

---

## 🛠 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Joblib
- Pytest
- GitHub Actions

---

## 📌 Future Improvements

- Add a bigger dataset
- Add user login
- Add weekly meal calendar
- Add automatic grocery prices
- Deploy online with Streamlit Cloud
- Add real recipe API integration

---

## 👨‍💻 Author

Student Machine Learning Project
