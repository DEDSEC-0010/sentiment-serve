"""
Request Schemas - Input validation using Pydantic.

Defines all request models with validation, examples, and documentation.
"""

from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    """Request body for single prediction."""

    text: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        description="Text to analyze for sentiment",
        examples=["I love this product!"],
    )

    @field_validator("text")
    @classmethod
    def validate_text(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Text cannot be empty or whitespace only")
        return v.strip()

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"text": "This is the best product I've ever used!"},
                {"text": "Terrible experience, very disappointed"},
                {"text": "It's okay, nothing special"},
            ]
        }
    }


class BatchPredictRequest(BaseModel):
    """Request body for batch predictions."""

    texts: list[str] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="List of texts to analyze (max 100)",
    )

    @field_validator("texts")
    @classmethod
    def validate_texts(cls, v: list[str]) -> list[str]:
        validated = []
        for i, text in enumerate(v):
            if not text or not text.strip():
                raise ValueError(f"Text at index {i} cannot be empty")
            if len(text) > 5000:
                raise ValueError(f"Text at index {i} exceeds 5000 character limit")
            validated.append(text.strip())
        return validated

    model_config = {
        "json_schema_extra": {
            "examples": [{"texts": ["I love this!", "This is terrible", "It's okay"]}]
        }
    }
