"""Complete documented example request bodies for both prediction classes."""

LOW_INCOME_EXAMPLE = {
    "age": 23,
    "workclass": "Private",
    "fnlgt": 200000,
    "education": "HS-grad",
    "education-num": 9,
    "marital-status": "Never-married",
    "occupation": "Other-service",
    "relationship": "Own-child",
    "race": "White",
    "sex": "Female",
    "capital-gain": 0,
    "capital-loss": 0,
    "hours-per-week": 25,
    "native-country": "United-States",
}

HIGH_INCOME_EXAMPLE = {
    "age": 50,
    "workclass": "Private",
    "fnlgt": 150000,
    "education": "Masters",
    "education-num": 14,
    "marital-status": "Married-civ-spouse",
    "occupation": "Exec-managerial",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital-gain": 15024,
    "capital-loss": 0,
    "hours-per-week": 55,
    "native-country": "United-States",
}
