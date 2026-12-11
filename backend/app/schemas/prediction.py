from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str | None = None
    model: str | None = None
    models: list[str] = Field(default_factory=list)
    classes: int = 0
