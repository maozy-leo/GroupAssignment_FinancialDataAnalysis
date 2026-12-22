"""Shared L2 table types and validated research parameters."""

from typing import Self

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator


Tables = dict[str, pd.DataFrame]


class StrictModel(BaseModel):
    """Reject unknown parameters and non-finite values at the service boundary."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)


class Variant(StrictModel):
    """A single moving average signal, in exchange sessions."""

    fast: int = Field(ge=2, le=500)
    slow: int = Field(ge=3, le=1000)


    @model_validator(mode="after")
    def check_windows(self) -> Self:
        if self.fast >= self.slow:
            raise ValueError(f"快线 {self.fast} 应短于慢线 {self.slow}")
        return self
