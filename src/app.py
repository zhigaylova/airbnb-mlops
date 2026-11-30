import joblib
import pandas as pd
import os

from pathlib import Path
from contextlib import asynccontextmanager
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", PROJECT_ROOT / "model" / "model.pkl"))
MODEL_VERSION = "1.0"

FEATURES = [
    "latitude",
    "longitude",
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "minimum_nights",
    "neighbourhood_cleansed",
    "property_type",
    "room_type",
]


#Pydantic-классы
class AirbnbInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    latitude: float = Field(ge=-90, le=90)
    longitude: float  = Field(ge=-180, le=180)
    accommodates: int = Field(ge=0)
    bathrooms: float | None = Field(default=None, ge=0)
    bedrooms: float | None  = Field(default=None, ge=0)
    beds: float | None  = Field(default=None, ge=0)
    minimum_nights: float = Field(ge=0)
    neighbourhood_cleansed: str = Field(min_length=1)
    property_type: str = Field(min_length=1)
    room_type: str = Field(min_length=1)

class BatchInput(BaseModel):
    rows: list[AirbnbInput] = Field(min_length=1, max_length=100)

class PredictionOutput(BaseModel):
    price: float
    model_version: str

class BatchOutput(BaseModel):
    predictions: list[float]
    count: int
    model_version: str

#функции для преобразования данных
def make_frame(data):
    return pd.DataFrame([data.model_dump()], columns=FEATURES)

def make_batch_frame(rows):
    return pd.DataFrame(
        [row.model_dump() for row in rows],
        columns=FEATURES
    )

#загрузка модели
@asynccontextmanager
async def lifespan(app):
    with MODEL_PATH.open("rb") as file:
        app.state.model = joblib.load(file)
    yield

#само приложение
app = FastAPI(title="Airbnb API", lifespan=lifespan)

#обработкчи API
@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": hasattr(app.state, "model")}

@app.get("/model")
def model_info():
    return {"version": MODEL_VERSION, "features": FEATURES, "model_type": "regression"}

@app.post("/predict", response_model=PredictionOutput)
def predict(data: AirbnbInput):
    result = app.state.model.predict(make_frame(data))
    return {"price": float(result[0]), "model_version": MODEL_VERSION}

@app.post("/predict-batch", response_model=BatchOutput)
def predict_batch(data: BatchInput):
    rows = make_batch_frame(data.rows)
    predictions = app.state.model.predict(rows).tolist()
    return {"predictions": predictions, "count": len(predictions), "model_version": MODEL_VERSION}
