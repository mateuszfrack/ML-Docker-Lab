from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ValidationError
from sklearn.linear_model import LinearRegression
import numpy as np

# Inicjalizacja aplikacji (Zad 1)
app = FastAPI(title="ML API Laboratorium 03")

# Trenowanie prostego modelu ML (Zad 2)
# Uzenie modelu zależności y = 2x + 1 na sztucznych danych
X_train = np.array([[1.0], [2.0], [3.0], [4.0]])
y_train = np.array([3.0, 5.0, 7.0, 9.0])
model = LinearRegression()
model.fit(X_train, y_train)

# Model danych wejściowych z walidacją (Zad 3)
# Pydantic automatycznie odrzuci requesty bez pola 'feature_x' lub ze złym typem danych
class PredictRequest(BaseModel):
    feature_x: float

# Zad 1: Endpoint główny
@app.get("/")
def read_root():
    return {"message": "Witaj w API model ML"}

# Zad 2 i 3: Endpoint predykcji z obsługą błędów
@app.post("/predict")
def predict(data: PredictRequest):
    try:
        # predykcja
        prediction = model.predict([[data.feature_x]])
        return {"prediction": float(prediction[0])}
    except Exception as e:
        # Zwracanie błędu w formacie JSON w razie problemów
        raise HTTPException(status_code=400, detail=f"Błąd podczas predykcji: {str(e)}")

# Zad 4: Dodatkowe endpointy info i health
@app.get("/info")
def get_info():
    return {
        "model_type": "LinearRegression",
        "features_count": 1,
        "description": "Prosty model regresji liniowej (y = 2x + 1)"
    }

@app.get("/health")
def health_check():
    return {"status": "ok"}