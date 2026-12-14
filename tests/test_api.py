import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

import src.app as api

def test_predict_endpoint(trained_pipeline, prepared_data, tmp_path, monkeypatch):
    _, X_test, _, _ = prepared_data

    #сохранение обученного Pipeline во временный файл
    model_path = tmp_path / "model.pkl"
    joblib.dump(trained_pipeline, model_path)

    #путь к модели в приложении
    monkeypatch.setattr(api, "MODEL_PATH", model_path)

    #тестовый запрос из одной строки X_test
    row = X_test.iloc[0]
    payload = {}
    for feature in api.FEATURES:
        value = row[feature]
        payload[feature] = None if pd.isna(value) else value

    #numpy-типы -> обычные Python-типы
    payload = {
        key: value.item() if isinstance(value, np.generic) else value
        for key, value in payload.items()
    }

    with TestClient(api.app) as client:
        response = client.post("/predict", json=payload)

    assert response.status_code == 200
    result = response.json()
    assert "price" in result
    assert isinstance(result["price"], float)
    assert np.isfinite(result["price"])
    assert result["model_version"] == api.MODEL_VERSION