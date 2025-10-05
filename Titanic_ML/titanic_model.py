import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib

def load_data():
    # Build full path relative to this script (avoids "file not found" errors)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(script_dir, "titanic.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Could not find '{csv_path}'. Make sure titanic.csv is in the same folder as this script.")
    df = pd.read_csv(csv_path)
    return df

def prepare_data(df):
    # Select only required columns (safe check)
    needed = ["Survived", "Pclass", "Sex", "Age", "Fare"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"The dataset is missing columns: {missing}. Available columns: {df.columns.tolist()}")

    data = df[needed].copy()

    # Map Sex to numeric
    data["Sex"] = data["Sex"].map({"male": 1, "female": 0})
    # Fill missing Age and Fare
    data["Age"].fillna(data["Age"].median(), inplace=True)
    data["Fare"].fillna(data["Fare"].median(), inplace=True)

    return data

def train_and_evaluate(data):
    X = data[["Pclass", "Sex", "Age", "Fare"]]
    y = data["Survived"]

    # If dataset too small or class imbalance, stratify may fail — handle it
    stratify = y if len(y.unique()) > 1 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=stratify
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, zero_division=0)

    return model, acc, cm, report

def save_model(model):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(script_dir, "titanic_rf_model.joblib")
    joblib.dump(model, out_path)
    return out_path

def predict_sample(model):
    # sample: 3rd class male, age 22, fare 7.25
    import pandas as pd
    sample = pd.DataFrame({
        "Pclass": [3],
        "Sex": [1],   # male
        "Age": [22],
        "Fare": [7.25]
    })
    pred = model.predict(sample)[0]
    prob = model.predict_proba(sample)[0,1] if hasattr(model, "predict_proba") else None
    return pred, prob

if __name__ == "__main__":
    print("Running Titanic model script (titanic_model.py)")
    try:
        df = load_data()
        print("Loaded titanic.csv — shape:", df.shape)
        data = prepare_data(df)
        print("Prepared data — first rows:\n", data.head())

        model, acc, cm, report = train_and_evaluate(data)
        print(f"\nModel accuracy on test set: {acc:.4f}")
        print("Confusion matrix:\n", cm)
        print("\nClassification report:\n", report)

        model_path = save_model(model)
        print(f"\nSaved trained model to: {model_path}")

        pred, prob = predict_sample(model)
        print("\nSample prediction (0 = not survived, 1 = survived):", pred)
        if prob is not None:
            print("Predicted survival probability:", round(prob, 3))

    except Exception as e:
        print("Error:", e)
        print("Make sure titanic.csv is in the same folder as this script and has columns: Survived,Pclass,Sex,Age,Fare")
