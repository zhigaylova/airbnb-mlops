def test_sample_df_not_empty(sample_df):
    assert not sample_df.empty

def test_sample_df_contains_target(sample_df):
    assert "price" in sample_df.columns

def test_prepare_data(prepared_data):
    X_train, X_test, y_train, y_test = prepared_data

    assert not X_train.empty
    assert not X_test.empty
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
    assert "price" not in X_train.columns
    assert "listing_id" not in X_train.columns
    assert "snapshot_date" not in X_train.columns