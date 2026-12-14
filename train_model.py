import os
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text
CLASS_ORDER = ["Apple", "Lemon", "Orange"]
FEATURES = ["sweetness", "sourness", "weight_g"]
TARGET = "fruit"
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "model.joblib")
def load_dataset():
    return pd.DataFrame({
        "sweetness": [2, 3, 3, 4, 4, 5, 3, 4, 6, 7, 7, 8,
                      8, 9, 6, 7, 5, 6, 7, 8, 8, 9, 7, 6],
        "sourness": [9, 8, 7, 8, 7, 6, 9, 6, 3, 2, 3, 2,
                     1, 1, 4, 3, 4, 3, 2, 3, 2, 1, 4, 2],
        "weight_g": [85, 90, 100, 110, 95, 105, 115, 120,
                     140, 150, 155, 160, 170, 180, 135, 145,
                     170, 190, 200, 210, 220, 230, 195, 185],
        "fruit": ["Lemon"] * 8 + ["Orange"] * 8 + ["Apple"] * 8,
    })
def print_heading(text):
    print("\n" + "=" * 62)
    print(f" {text}")
    print("=" * 62)
def main():
    df = load_dataset()
    X = df[FEATURES]
    y = df[TARGET]
    print_heading("STEP 1 : DATASET")
    print(f"Total records : {len(df)}")
    print(f"Features      : {', '.join(FEATURES)}")
    print(f"Classes       : {', '.join(sorted(y.unique()))}")
    print("\nClass distribution:")
    print(y.value_counts().sort_index().to_string())
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    print_heading("STEP 2 : TRAIN / TEST SPLIT")
    print(f"Training set : {X_train.shape[0]} records  {X_train.shape}")
    print(f"Testing set  : {X_test.shape[0]} records  {X_test.shape}")
    model = DecisionTreeClassifier(max_depth=3, random_state=42)
    model.fit(X_train, y_train)
    print_heading("STEP 3 : TRAINING")
    print("DecisionTreeClassifier(max_depth=3, random_state=42) trained "
          "on the training set only.")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred) * 100
    print_heading("STEP 4 : EVALUATION ON UNSEEN TEST DATA")
    print(f"Actual    : {y_test.tolist()}")
    print(f"Predicted : {y_pred.tolist()}")
    print(f"\nTest Accuracy : {accuracy:.2f}%")
    cm = confusion_matrix(y_test, y_pred, labels=CLASS_ORDER)
    print(f"\nConfusion Matrix (class order: {', '.join(CLASS_ORDER)})")
    header = "              " + "".join(f"{c:>9}" for c in CLASS_ORDER)
    print("                        Predicted")
    print(header)
    for name, row in zip(CLASS_ORDER, cm):
        print(f"Actual {name:<7}" + "".join(f"{v:>9}" for v in row))
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, labels=CLASS_ORDER, zero_division=0))
    print_heading("STEP 5 : LEARNED DECISION RULES")
    print(export_text(model, feature_names=FEATURES))
    print_heading("STEP 6 : SAMPLE PREDICTIONS")
    samples = pd.DataFrame(
        [[3, 8, 100], [8, 3, 155], [7, 3, 210]], columns=FEATURES
    )
    for (_, row), predicted in zip(samples.iterrows(), model.predict(samples)):
        print(f"sweetness={row.sweetness:>2}, sourness={row.sourness:>2}, "
              f"weight={row.weight_g:>3} g  ->  {predicted}")
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump({"model": model, "accuracy": accuracy}, MODEL_PATH)
    print_heading("STEP 7 : MODEL SAVED")
    print(f"Saved model and test accuracy to : {MODEL_PATH}")
    print("Keys stored : 'model', 'accuracy'")
    print("\nNext step  :  python app.py")
if __name__ == "__main__":
    main()