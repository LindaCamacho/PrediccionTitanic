from django.shortcuts import render
import pandas as pd
import joblib
from pathlib import Path

# Ruta al modelo entrenado
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "model_pipeline.joblib"
model = joblib.load(MODEL_PATH)

def index(request):
    result = None

    if request.method == "POST":
        # Obtener datos del formulario
        data = {
            "Pclass": int(request.POST.get("Pclass", 3)),
            "Sex": request.POST.get("Sex", "male"),
            "Age": float(request.POST.get("Age", 0)),
            "SibSp": int(request.POST.get("SibSp", 0)),
            "Parch": int(request.POST.get("Parch", 0)),
            "Fare": float(request.POST.get("Fare", 0)),
            "Embarked": request.POST.get("Embarked", "S")
        }
        # Crear DataFrame
        df = pd.DataFrame([data])

        # Hacer predicción
        pred = int(model.predict(df)[0])
        proba = float(model.predict_proba(df)[0, 1])

        result = {"pred": pred, "probability": round(proba * 100, 2)}

    return render(request, "index.html", {"result": result})
