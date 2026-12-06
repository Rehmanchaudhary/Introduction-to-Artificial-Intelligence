# schemas.py -- Pydantic request/response models for the Titanic API.
#
# Design decision (Lab 6, Task 6.6): the four fields are StrictStr, NOT
# Literal[...]. That is deliberate:
#   * a missing field, or a non-string value (e.g. PClass: 1), is rejected
#     by Pydantic BEFORE the handler runs  -> HTTP 422.
#   * a well-formed string the encoders have never seen (e.g. "Fourth")
#     passes validation, reaches the handler, and LabelEncoder.transform
#     raises ValueError there               -> HTTP 400.
# Using Literal[...] would collapse both failures into a 422 and make the
# 400 path unreachable, so the lab's two-failure contract could not be
# demonstrated. The allowed values are documented here and served live
# by GET /metadata, straight from the fitted encoders.

from pydantic import BaseModel, StrictStr
from typing import Literal


class PredictRequest(BaseModel):
    PClass: StrictStr    # "First" | "Second" | "Third"
    Gender: StrictStr    # "Female" | "Male"
    Sibling: StrictStr   # "Zero" | "One" | "Two" | "Three"
    Embarked: StrictStr  # "Southampton" | "Cherbourg" | "Queenstown"


class PredictResponse(BaseModel):
    predicted_label: int
    prediction: Literal["SURVIVED", "NOT SURVIVED"]
    # The SVC was trained with probability=False, so it has no
    # predict_proba. We report None rather than invent a constant
    # "confidence" (a fixed 0.85 would be worse than no number at all).
    confidence: float | None = None
    # The integer codes the encoders produced, in model feature order.
    encoded_features: dict[str, int]
