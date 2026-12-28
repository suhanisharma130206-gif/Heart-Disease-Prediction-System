import tkinter as tk
from tkinter import messagebox
import pandas as pd
import os
from datetime import datetime

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from openpyxl import Workbook, load_workbook


# ==========================================
# STEP 1: PROJECT DEFINITION
# ==========================================

PROJECT_NAME = "HEART DISEASE PREDICTION SYSTEM"

# ==========================================
# STEP 2: DATA COLLECTION
# ==========================================

URL = (
    "https://archive.ics.uci.edu/ml/"
    "machine-learning-databases/heart-disease/"
    "processed.cleveland.data"
)

COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "target"
]

FEATURES = COLUMNS[:-1]

EXCEL_FILE = os.path.join(
    os.getcwd(), "Heart_Disease_Results.xlsx"
)


# ==========================================
# STEP 3: DATA PREPROCESSING
# ==========================================

def load_dataset():

    data = pd.read_csv(
        URL,
        header=None,
        names=COLUMNS,
        na_values="?"
    )

    data = data.apply(pd.to_numeric, errors="coerce")

    data = data.dropna(subset=["target"])

    X = data[FEATURES]
    y = (data["target"] > 0).astype(int)

    if len(data) < 20 or y.nunique() != 2:
        raise ValueError("Dataset is not suitable for training.")

    return X, y


# ==========================================
# STEP 4: DATA EXPLORATION
# ==========================================

print("Loading Heart Disease Dataset...")

try:

    X, y = load_dataset()

    print("Dataset Loaded Successfully!")
    print("Total Records:", len(X))
    print("Missing Values:", X.isnull().sum().sum())

except Exception as e:

    print("Dataset Loading Error:", e)

    raise SystemExit(
        "Please check your internet connection and run again."
    )


# ==========================================
# STEP 5: MODEL SELECTION
# ==========================================

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),

    ("classifier", RandomForestClassifier(
        n_estimators=150,
        random_state=42,
        class_weight="balanced"
    ))
])


# ==========================================
# STEP 6: MODEL TRAINING
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

model.fit(X_train, y_train)

print("Model Training Completed!")


# ==========================================
# STEP 7: MODEL TESTING
# ==========================================

test_predictions = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    test_predictions
)

print("Testing Accuracy:", round(accuracy * 100, 2), "%")


# ==========================================
# STEP 8: PREDICTION AND EVALUATION
# ==========================================

def create_excel():

    if not os.path.exists(EXCEL_FILE):

        wb = Workbook()
        ws = wb.active
        ws.title = "Heart Predictions"

        ws.append([
            "Date",
            "Age",
            "Sex",
            "Chest Pain",
            "Blood Pressure",
            "Cholesterol",
            "Fasting Sugar",
            "Rest ECG",
            "Maximum Heart Rate",
            "Exercise Angina",
            "Oldpeak",
            "Slope",
            "Major Vessels",
            "Thal",
            "Prediction"
        ])

        wb.save(EXCEL_FILE)


create_excel()


# ==========================================
# TKINTER WINDOW
# ==========================================

root = tk.Tk()

root.title("Heart Disease Prediction System")
root.geometry("750x900")
root.configure(bg="#EAF2F8")

root.resizable(True, True)


# ==========================================
# HEADING
# ==========================================

tk.Label(
    root,
    text="HEART DISEASE",
    font=("Arial", 24, "bold"),
    bg="#EAF2F8",
    fg="#123B60"
).pack(pady=(15, 0))

tk.Label(
    root,
    text="PREDICTION SYSTEM",
    font=("Arial", 18, "bold"),
    bg="#EAF2F8",
    fg="#167D55"
).pack()

tk.Label(
    root,
    text="AI & MACHINE LEARNING PROJECT",
    font=("Arial", 11, "bold"),
    bg="#EAF2F8",
    fg="#555555"
).pack(pady=8)


# ==========================================
# INPUT FIELDS
# ==========================================

form = tk.Frame(root, bg="#EAF2F8")
form.pack(pady=10)

fields = {
    "age": "Age",
    "sex": "Sex (1=Male, 0=Female)",
    "cp": "Chest Pain Type (1-4)",
    "trestbps": "Blood Pressure",
    "chol": "Cholesterol",
    "fbs": "Fasting Sugar (0/1)",
    "restecg": "Rest ECG (0-2)",
    "thalach": "Maximum Heart Rate",
    "exang": "Exercise Angina (0/1)",
    "oldpeak": "Oldpeak",
    "slope": "Slope (1-3)",
    "ca": "Major Vessels (0-3)",
    "thal": "Thal (3, 6, 7)"
}

entries = {}

for row, (key, label) in enumerate(fields.items()):

    tk.Label(
        form,
        text=label,
        font=("Arial", 10, "bold"),
        bg="#EAF2F8",
        fg="#222222",
        width=30,
        anchor="w"
    ).grid(row=row, column=0, padx=12, pady=5)

    entry = tk.Entry(
        form,
        font=("Arial", 11),
        width=23,
        relief="solid",
        bd=1
    )

    entry.grid(row=row, column=1, padx=12, pady=5)

    entries[key] = entry


# ==========================================
# INPUT VALIDATION
# ==========================================

def validate_input(values):

    if not 1 <= values[0] <= 120:
        raise ValueError("Enter a valid age.")

    category_rules = {
        "sex": [0, 1],
        "cp": [1, 2, 3, 4],
        "fbs": [0, 1],
        "restecg": [0, 1, 2],
        "exang": [0, 1],
        "slope": [1, 2, 3],
        "ca": [0, 1, 2, 3],
        "thal": [3, 6, 7]
    }

    for key, allowed in category_rules.items():

        value = values[FEATURES.index(key)]

        if value not in allowed:
            raise ValueError(
                "Invalid value for " + key
            )


# ==========================================
# EXCEL SAVE FUNCTION
# ==========================================

def save_result(values, result):

    wb = load_workbook(EXCEL_FILE)
    ws = wb.active

    ws.append([
        datetime.now().strftime("%d-%m-%Y %H:%M"),
        *values,
        result
    ])

    wb.save(EXCEL_FILE)


# ==========================================
# PREDICTION FUNCTION
# ==========================================

def predict_heart_disease():

    try:

        values = []

        for key in FEATURES:

            text_value = entries[key].get().strip()

            if not text_value:
                raise ValueError(
                    "Please fill all the fields."
                )

            value = float(text_value)

            if not pd.notna(value):
                raise ValueError("Enter valid numbers.")

            values.append(value)

        validate_input(values)

        input_data = pd.DataFrame(
            [values],
            columns=FEATURES
        )

        prediction = int(model.predict(input_data)[0])

        if prediction == 1:

            result = "POSITIVE - HEART DISEASE PATTERN"

            result_label.config(
                text="⚠️ POSITIVE MODEL RESULT\n"
                     "Heart Disease Pattern Detected",
                fg="#C62828"
            )

        else:

            result = "NEGATIVE - NO HEART DISEASE PATTERN"

            result_label.config(
                text="✓ NEGATIVE MODEL RESULT\n"
                     "No Heart Disease Pattern Detected",
                fg="#16834A"
            )

        save_result(values, result)

        messagebox.showinfo(
            "Prediction Completed",
            result +
            "\n\nTesting Accuracy: " +
            str(round(accuracy * 100, 2)) +
            "%\n\nExcel Report Saved Successfully!"
            "\n\nThis is an educational prediction only."
        )

    except ValueError as e:

        messagebox.showerror(
            "Input Error",
            str(e)
        )

    except Exception as e:

        messagebox.showerror(
            "System Error",
            str(e)
        )


# ==========================================
# CLEAR FUNCTION
# ==========================================

def clear_fields():

    for entry in entries.values():
        entry.delete(0, tk.END)

    result_label.config(
        text="YOUR RESULT WILL APPEAR HERE",
        fg="#123B60"
    )


# ==========================================
# BUTTONS
# ==========================================

tk.Button(
    root,
    text="PREDICT HEART DISEASE",
    command=predict_heart_disease,
    font=("Arial", 13, "bold"),
    bg="#167D55",
    fg="white",
    width=27,
    height=2,
    cursor="hand2"
).pack(pady=10)


tk.Button(
    root,
    text="CLEAR ALL",
    command=clear_fields,
    font=("Arial", 11, "bold"),
    bg="#DCE6F1",
    fg="#123B60",
    width=20,
    cursor="hand2"
).pack(pady=5)


# ==========================================
# RESULT DISPLAY
# ==========================================

result_label = tk.Label(
    root,
    text="YOUR RESULT WILL APPEAR HERE",
    font=("Arial", 14, "bold"),
    bg="#EAF2F8",
    fg="#123B60",
    wraplength=650,
    justify="center"
)

result_label.pack(pady=15)


# ==========================================
# ACCURACY DISPLAY
# ==========================================

tk.Label(
    root,
    text="MODEL TESTING ACCURACY: "
    + str(round(accuracy * 100, 2)) + "%",
    font=("Arial", 12, "bold"),
    bg="#EAF2F8",
    fg="#123B60"
).pack(pady=5)


# ==========================================
# FOOTER
# ==========================================

tk.Label(
    root,
    text="Educational Project | Random Forest ML",
    font=("Arial", 10),
    bg="#EAF2F8",
    fg="#555555"
).pack(pady=5)

tk.Label(
    root,
    text="Not a medical diagnosis. Consult a qualified doctor.",
    font=("Arial", 9),
    bg="#EAF2F8",
    fg="#C62828"
).pack(pady=5)


# ==========================================
# START APPLICATION
# ==========================================

root.mainloop()
