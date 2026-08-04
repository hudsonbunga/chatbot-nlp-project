from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    """
    Pydantic schema validating an incoming single text query from a client application.
    """

    text: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="The raw text query submitted by the customer.",
        examples=["I forgot my password, can you help me reset it?"],
    )


class PredictionResponse(BaseModel):
    """
    Pydantic schema defining the validated prediction response payload.
    """

    intent: str = Field(..., description="The predicted intent classification label.")
    confidence: float = Field(
        ...,
        description="The model's probability score / confidence level for the prediction.",
    )
    timestamp: str = Field(
        ...,
        description="ISO 8601 formatted string indicating prediction completion time.",
    )
    model_version: str = Field(
        ...,
        description="The exact semantic version of the serving model loaded from the registry.",
    )


class BatchPredictionRequest(BaseModel):
    """
    Pydantic schema validating a batch list of text queries for high-throughput prediction.
    """

    queries: list[PredictionRequest] = Field(
        ...,
        min_items=1,
        max_items=100,
        description="A list of raw text queries to process in batch.",
    )


class BatchPredictionResponse(BaseModel):
    """
    Pydantic schema defining the array response payload of batch predictions.
    """

    predictions: list[PredictionResponse] = Field(
        ...,
        description="A list of prediction response objects matching input query positions.",
    )


class HealthResponse(BaseModel):
    """
    Pydantic schema validating the system's operational health state.
    """

    status: str = Field(
        ..., description="Overall API server status indicator (e.g. 'healthy')."
    )
    model_loaded: bool = Field(
        ...,
        description="Flag indicating if model binaries are successfully cached in RAM.",
    )
    model_version: str = Field(
        ..., description="The active model version currently serving traffic."
    )
