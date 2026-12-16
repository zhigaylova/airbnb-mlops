# Airbnb MLOps

Курсовой проект по MLOps.
Проект посвящён построению ML pipeline для предсказания стоимости Airbnb listings, тестированию модели и анализу результатов инференса.

**Data source:** [Inside Airbnb](https://insideairbnb.com/).

## Project Overview

Основные этапы проекта:

1. Загрузка и подготовка данных.
2. Обучение ML-модели и сохранение обученного pipeline.
3. Создание REST API для получения предсказаний.
4. Тестирование компонентов проекта с помощью pytest.
5. Создание локального Streamlit-интерфейса для анализа результатов инференса.
6. Сравнение распределений предсказаний на базовой и новой выборках.

## Project Structure

```text
airbnb-mlops/
│
├── data/
│   ├── listing.csv
│   └── new_listings.csv
│
├── model/
│   └── model.pkl
│
├── src/
│   ├── train.py
│   ├── app.py
│   └── generate_new_data.py
│
├── tests/
│   ├── conftest.py
│   ├── test_data.py
│   ├── test_pipeline.py
│   ├── test_model_io.py
│   └── test_api.py
│
├── streamlit_app.py
├── README.md
└── .gitignore
```

## Technologies

- Python 3.11
- Conda
- Pandas
- NumPy
- Scikit-learn
- MLflow
- FastAPI
- Streamlit
- Altair
- Pytest
- Joblib
- Boto3
- Git

## Environment Setup

The project uses a Conda environment named `mlops26` with Python 3.11.
Create the environment:

```bash
conda create -n mlops26 python=3.11
```

Activate the environment:

```bash
conda activate mlops26
```

Install the required packages:

```bash
pip install pandas numpy scikit-learn mlflow fastapi uvicorn pytest httpx joblib boto3 jupyterlab ipykernel
```

For the Streamlit interface, install:

```bash
pip install streamlit altair
```

## Data Source

The original dataset is based on Inside Airbnb data.

Data can be loaded from Yandex Cloud S3 using Boto3:

- **Endpoint:** https://storage.yandexcloud.net
- **Bucket:** `mlops26-course-bucket`
- **Object key:** `prepared/train.csv`

Alternatively, the project can use a local CSV file stored in the `data/` directory.

The main local dataset is `data/listing.csv`.

## Model Training

The model training pipeline is implemented in:

```text
src/train.py
```

The pipeline includes data preparation, preprocessing of numerical and categorical features, model training and saving the fitted pipeline.

The trained model is saved to:

```text
model/model.pkl
```

The model uses an ElasticNet regression algorithm.

## API

The REST API is implemented using FastAPI:

```text
src/app.py
```

The API loads the saved model and provides predictions for incoming listing data.

## Testing

The project uses pytest for automated testing.

Tests cover:

- Data loading and preparation.
- Preprocessing pipeline.
- Model predictions.
- Model serialization and deserialization.
- API prediction endpoint.

Run tests from the project root:

```bash
pytest -v
```

## Streamlit Prediction Monitor

The project includes a local Streamlit interface for analyzing model inference results.

Run the application from the project root:

```bash
streamlit run streamlit_app.py
```

The interface provides:

- Automatic loading of the baseline dataset and trained model.
- Upload of a new CSV dataset.
- Generation of predictions using the trained model.
- Number of objects and summary statistics.
- Prediction distribution visualization (histogram).
- Comparison of prediction distributions (boxplot).
- Baseline vs. new data comparison.
- Export of predictions to CSV.
- MAE and RMSE calculation for the baseline dataset when actual prices are available.

### Synthetic New Data

Since an additional real-world dataset is not available, a synthetic dataset is generated from the original listings.

Run:

```bash
python src/generate_new_data.py
```

The script modifies selected listing features to simulate changes in incoming data and saves the result as:

```text
data/new_listings.csv
```

This dataset is used to demonstrate the comparison of baseline and new prediction distributions.

**Note:** Synthetic data is used for educational demonstration purposes. It does not represent actual new Airbnb listings. Since the original prices are not valid ground-truth labels for modified listings, MAE and RMSE are not calculated for the synthetic dataset.

## S3 Credentials

S3 access credentials are stored locally and must not be committed to the Git repository.
Keep credentials in a separate configuration file or environment variables and add sensitive files to `.gitignore`.
Never publish access keys or secret keys in the repository.
