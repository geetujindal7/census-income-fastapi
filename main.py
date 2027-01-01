"""FastAPI serving the pre-trained Census income classifier."""

from functools import lru_cache
from typing import Annotated, Literal

import pandas as pd
from fastapi import Body, FastAPI
from pydantic import BaseModel, ConfigDict, Field

from starter.examples import HIGH_INCOME_EXAMPLE, LOW_INCOME_EXAMPLE
from starter.ml.data import CAT_FEATURES, FEATURE_COLUMNS, process_data
from starter.ml.model import inference, load_artifacts

app = FastAPI(
    title="Census Income Prediction API",
    description="Educational binary classification of annual Census income.",
    version="1.0.0",
)
GREETING = "Welcome to the Census Income Prediction API!"
Prediction = Literal["<=50K", ">50K"]


class CensusInput(BaseModel):
    """A complete Census observation, retaining original CSV field aliases."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [LOW_INCOME_EXAMPLE]},
    )
    age: int = Field(gt=0)
    workclass: str
    fnlgt: int = Field(ge=0)
    education: str
    education_num: int = Field(alias="education-num", ge=0)
    marital_status: str = Field(alias="marital-status")
    occupation: str
    relationship: str
    race: str
    sex: str
    capital_gain: int = Field(alias="capital-gain", ge=0)
    capital_loss: int = Field(alias="capital-loss", ge=0)
    hours_per_week: int = Field(alias="hours-per-week", gt=0, le=168)
    native_country: str = Field(alias="native-country")


@lru_cache(maxsize=1)
def get_artifacts():
    """Load the persisted model and fitted preprocessors once per process."""
    return load_artifacts()


@app.get("/")
def root() -> dict[str, str]:
    """Return a welcome message."""
    return {"message": GREETING}


@app.post("/model", response_model=Prediction)
def predict(
    person: Annotated[CensusInput, Body(openapi_examples={
        "lower_income": {
            "summary": "Example: lower income",
            "value": LOW_INCOME_EXAMPLE,
        },
        "higher_income": {
            "summary": "Example: higher income",
            "value": HIGH_INCOME_EXAMPLE,
        },
    })],
) -> Prediction:
    """Return the predicted annual income category."""
    model, encoder, lb = get_artifacts()
    frame = pd.DataFrame([person.model_dump(by_alias=True)],
                         columns=FEATURE_COLUMNS)
    x, _, _, _ = process_data(
        frame, CAT_FEATURES, training=False, encoder=encoder, lb=lb,
    )
    predicted = lb.inverse_transform(inference(model, x))[0]
    return str(predicted)
