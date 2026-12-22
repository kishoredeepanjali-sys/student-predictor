# Student Performance & Academic Risk Predictor

A working AI/ML mini project built with Python, Scikit-learn and Streamlit.

## Features
- Takes attendance, daily study hours, previous marks, assignment score and backlog count.
- Predicts an estimated performance score using Random Forest Regression.
- Displays a simple low/moderate/high academic-support category.
- Shows dataset charts, model feature importance and test metrics.
- Runs locally; no paid API or internet connection is required after dependencies are installed.

## Important dataset note
`data/student_performance.csv` is a **synthetic/illustrative dataset** generated for a classroom demonstration. It is not collected from real students. The model's predictions and evaluation metrics therefore demonstrate the ML workflow only. Do not use the result to make real academic decisions. For real use, train and validate on consented, anonymised institutional data.

## Run on Windows
1. Install Python 3.10 or newer.
2. Extract the ZIP folder.
3. Open Command Prompt inside the extracted `Student_Performance_Predictor` folder.
4. Create a virtual environment:
   ```bash
   py -m venv .venv
   ```
5. Activate it:
   ```bash
   .venv\Scripts\activate
   ```
6. Install libraries:
   ```bash
   python -m pip install -r requirements.txt
   ```
7. Start the app:
   ```bash
   streamlit run app.py
   ```
8. Streamlit will open the project in your browser (usually at `http://localhost:8501`).

## Project structure
```
Student_Performance_Predictor/
├── app.py
├── requirements.txt
├── README.md
├── PROJECT_REPORT.md
├── VIVA_QUESTIONS.md
└── data/
    └── student_performance.csv
```

## Suggested live demo
Try two different inputs:
- Strong profile: attendance 92, study hours 5, previous marks 82, assignment 88, backlogs 0.
- Support-needed profile: attendance 48, study hours 1, previous marks 42, assignment 45, backlogs 3.

The output may vary slightly if you change the model or dataset. Explain that this is an estimated score, not a guaranteed final mark.
