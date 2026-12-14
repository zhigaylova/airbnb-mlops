import numpy as np
from scipy import sparse

def test_preprocessor_transforms_features(prepared_data, trained_pipeline):
    X_train, X_test, y_train, y_test = prepared_data

    preprocessor = trained_pipeline.named_steps["preprocessor"]
    X_transformed = preprocessor.transform(X_test)

    #число строк не должно измениться
    assert X_transformed.shape[0] == len(X_test)

    #после преобразования должны остаться признаки
    assert X_transformed.shape[1] > 0

    #проверка отсутствие бесконечных значений и NaN
    if sparse.issparse(X_transformed):
        values = X_transformed.data
    else:
        values = np.asarray(X_transformed)
    assert np.isfinite(values).all()


def test_pipeline_predicts_correct_number(prepared_data, trained_pipeline):
    X_train, X_test, y_train, y_test = prepared_data
    predictions = trained_pipeline.predict(X_test)
    #количество предсказаний соответствует количеству объектов
    assert len(predictions) == len(X_test)
   
    #предсказания должны быть конечными числами
    assert np.isfinite(predictions).all()
