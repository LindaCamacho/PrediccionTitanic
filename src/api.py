from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import joblib
import pandas as pd
from pathlib import Path

# Base del proyecto (ejemplo: ~/Docs/Parcial2/src → ~/Docs/Parcial2)
BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent

app = FastAPI()

# Rutas correctas para templates y static
templates = Jinja2Templates(directory=ROOT_DIR / "templates")
app.mount("/static", StaticFiles(directory=ROOT_DIR / "static"), name="static")

# Carga el modelo entrenado
model = joblib.load(ROOT_DIR / "models" / "model_pipeline.joblib")


@app.get("/", response_class=HTMLResponse)
def formulario(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/predict", response_class=HTMLResponse)
def predict(
    request: Request,
    Pclass: int = Form(...),
    Sex: str = Form(...),
    Age: float = Form(...),
    SibSp: int = Form(...),
    Parch: int = Form(...),
    Fare: float = Form(...),
    Embarked: str = Form(...),
):
    # Crear DataFrame con los datos del formulario
    input_data = pd.DataFrame([{
        "Pclass": Pclass,
        "Sex": Sex,
        "Age": Age,
        "SibSp": SibSp,
        "Parch": Parch,
        "Fare": Fare,
        "Embarked": Embarked
    }])

    # Hacer la predicción
    pred = int(model.predict(input_data)[0])
    proba = float(model.predict_proba(input_data)[0, 1])

    result = {"pred": pred, "probability": round(proba * 100, 2)}

    return templates.TemplateResponse("index.html", {"request": request, "result": result})