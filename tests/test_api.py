"""Test the real saved model through the FastAPI interface."""

from fastapi.testclient import TestClient

from main import GREETING, app
from starter.examples import HIGH_INCOME_EXAMPLE, LOW_INCOME_EXAMPLE
from starter.ml.data import FEATURE_COLUMNS

client = TestClient(app)


def test_get_root():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": GREETING}


def test_post_lower_income():
    response = client.post("/model", json=LOW_INCOME_EXAMPLE)
    assert response.status_code == 200
    assert response.json() == "<=50K"


def test_post_higher_income():
    response = client.post("/model", json=HIGH_INCOME_EXAMPLE)
    assert response.status_code == 200
    assert response.json() == ">50K"


def test_post_invalid_body():
    response = client.post("/model", json={"age": 25})
    assert response.status_code == 422
    assert response.json()["detail"]


def test_openapi_has_examples_with_all_original_fields():
    response = client.get("/openapi.json")
    assert response.status_code == 200
    schema = response.json()
    body = schema["paths"]["/model"]["post"]["requestBody"]
    examples = body["content"]["application/json"]["examples"]
    assert set(examples) == {"lower_income", "higher_income"}
    for example in examples.values():
        assert set(example["value"]) == set(FEATURE_COLUMNS)
