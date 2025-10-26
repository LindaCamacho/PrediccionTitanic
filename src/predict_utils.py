# src/predict_utils.py
from typing import Dict
import pandas as pd

FEATURE_ORDER = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']

def json_to_dataframe(payload: Dict) -> pd.DataFrame:
    """Convierte un diccionario (p. ej. JSON) a DataFrame con las columnas necesarias."""
    # crear fila por defecto con NaNs si faltan campos
    row = {k: payload.get(k, None) for k in FEATURE_ORDER}
    df = pd.DataFrame([row], columns=FEATURE_ORDER)
    return df