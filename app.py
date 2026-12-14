import os
import joblib
import pandas as pd
from flask import Flask, render_template, request
FEATURES = ["sweetness", "sourness", "weight_g"]
MODEL_PATH = os.path.join("model", "model.joblib")
RATING_MIN, RATING_MAX = 0, 10
WEIGHT_MIN, WEIGHT_MAX = 50, 300
app = Flask(__name__)
if not os.path.exists(MODEL_PATH):
    raise SystemExit(
        f"'{MODEL_PATH}' not found. Run 'python train_model.py' first."
    )
saved = joblib.load(MODEL_PATH)
model = saved["model"]
accuracy = saved["accuracy"]
def read_value(field, label, low, high, unit=""):
    raw = request.form.get(field, "").strip()
    if raw == "":
        return None, f"{label} is required."
    try:
        value = float(raw)
    except ValueError:
        return None, f"{label} must be a number."
    if not low <= value <= high:
        return None, f"{label} must be between {low} and {high}{unit}."
    return value, None
@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    error = ""
    form = {}
    if request.method == "POST":
        form = {f: request.form.get(f, "") for f in FEATURES}
        sweetness, err1 = read_value("sweetness", "Sweetness", RATING_MIN, RATING_MAX)
        sourness, err2 = read_value("sourness", "Sourness", RATING_MIN, RATING_MAX)
        weight, err3 = read_value("weight_g", "Weight", WEIGHT_MIN, WEIGHT_MAX, " g")
        error = next((e for e in (err1, err2, err3) if e), "")
        if not error:
            sample = pd.DataFrame(
                [[sweetness, sourness, weight]], columns=FEATURES
            )
            result = {
                "fruit": model.predict(sample)[0],
                "sweetness": f"{sweetness:g}",
                "sourness": f"{sourness:g}",
                "weight_g": f"{weight:g}",
            }
    return render_template(
        "index.html", result=result, error=error, form=form, accuracy=accuracy
    )
if __name__ == "__main__":
    app.run(debug=False)