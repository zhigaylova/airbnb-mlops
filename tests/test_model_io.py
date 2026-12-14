import joblib
import numpy as np


def test_save_and_load_pipeline(trained_pipeline, prepared_data, tmp_path):
    _, X_test, _, _ = prepared_data

    #cохранение Pipeline во временную папку
    model_path = tmp_path / "model.pkl"
    joblib.dump(trained_pipeline, model_path)

    #загрузка Pipeline
    loaded_pipeline = joblib.load(model_path)

    #предсказания обеих моделей
    original_predictions = trained_pipeline.predict(X_test)
    loaded_predictions = loaded_pipeline.predict(X_test)

    #проверка совпадений предсказаний
    np.testing.assert_allclose(
        original_predictions,
        loaded_predictions
    )