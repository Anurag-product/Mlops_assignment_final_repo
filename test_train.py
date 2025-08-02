import pytest
from src import utils
from sklearn.linear_model import LinearRegression

def test_data_load():
    X_train, X_test, y_train, y_test = utils.load_data()
    assert X_train.shape[0] > 0

def test_model_training():
    X_train, X_test, y_train, y_test = utils.load_data()
    model = utils.train_model(X_train, y_train)
    assert isinstance(model, LinearRegression)
    assert hasattr(model, "coef_")

def test_model_performance():
    X_train, X_test, y_train, y_test = utils.load_data()
    model = utils.train_model(X_train, y_train)
    r2, _ = utils.evaluate_model(model, X_test, y_test)
    assert r2 > 0.5
