import pytest
import pandas as pd

from src.train import (
    LOCAL_PATH,
    prepare_data,
    create_pipeline,
    train_model
)

@pytest.fixture(scope="session")
def sample_df():
    """Read a small sample of the Airbnb dataset."""
    return pd.read_csv(LOCAL_PATH, nrows=200)

@pytest.fixture(scope="session")
def prepared_data(sample_df):
    """Prepare train and test datasets."""
    return prepare_data(sample_df)

@pytest.fixture(scope="session")
def trained_pipeline(prepared_data):
    """Create and train a Pipeline on a small dataset."""
    X_train, X_test, y_train, y_test = prepared_data
    pipe = create_pipeline(X_train)
    pipe = train_model(pipe, X_train, y_train)
    return pipe
