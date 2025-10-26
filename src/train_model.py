# src/train_model.py
import joblib
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier


def train_and_save(csv_path: str = 'data/titanic.csv', out_path: str = 'models/model_pipeline.joblib'):
    df = pd.read_csv(csv_path)

    # Target
    y = df['Survived']

    # Características propuestas
    features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
    X = df[features]

    # Columnas numéricas y categóricas
    num_cols = ['Age', 'SibSp', 'Parch', 'Fare']
    cat_cols = ['Pclass', 'Sex', 'Embarked']

    # Pipelines
    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer([
        ('num', num_pipeline, num_cols),
        ('cat', cat_pipeline, cat_cols)
    ])

    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('clf', RandomForestClassifier(n_estimators=100, random_state=42))
    ])

    # split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline.fit(X_train, y_train)

    # evaluación rápida
    score = pipeline.score(X_test, y_test)
    print(f'Model accuracy on test set: {score:.4f}')

    # guardar
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, out)
    print(f'Model saved to {out}\\n')


if __name__ == '__main__':
    train_and_save()
