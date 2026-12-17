from pydantic import BaseModel, ConfigDict, Field, model_validator


class PredictIn(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    open: float = Field(gt=0, le=1e9, examples=[20000])
    high: float = Field(gt=0, le=1e9, examples=[20200])
    low: float = Field(gt=0, le=1e9, examples=[19900])
    close: float = Field(gt=0, le=1e9, examples=[20100])
    volume: float = Field(ge=0, le=1e18, examples=[500])
    number_of_trades: int = Field(ge=0, le=1000000000, examples=[8000])
    weekday: int = Field(ge=0, le=6, examples=[0])
    hour: int = Field(ge=0, le=23, examples=[12])

    @model_validator(mode="after")
    def check(self):
        if self.low > min(self.open, self.close) or self.high < max(
            self.open, self.close
        ):
            raise ValueError("Нарушены границы цены")
        return self
