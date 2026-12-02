"""Pydantic schemas for Medallion Blob and Cosmos DB endpoints."""

from typing import Any, Literal
from pydantic import BaseModel, Field

MedallionLayer = Literal["bronze", "silver", "gold"]


class BlobItemInfo(BaseModel):
    name: str
    size_bytes: int
    content_type: str | None = None
    last_modified: str | None = None


class BronzeIngestRequest(BaseModel):
    files: list[str] | None = Field(
        default=None,
        description="Optional list of CSV filenames in dataset/. Defaults to all CSVs.",
    )
    prefix: str = Field(default="raw", description="Blob prefix inside the bronze container.")


class GoldDemandRecord(BaseModel):
    id: str = Field(..., description="Unique document ID, e.g. '2017-08-16_store-1_GROCERY I' or summary key.")
    date: str
    store_nbr: int
    family: str | None = None
    predicted_sales: float = Field(..., ge=0)
    onpromotion: int | None = None
    city: str | None = None
    state: str | None = None
    store_type: str | None = None
    batch_run_id: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class GoldDemandBatchRequest(BaseModel):
    records: list[GoldDemandRecord] = Field(..., min_length=1)


class UserCreate(BaseModel):
    id: str = Field(..., description="Unique user identifier")
    username: str
    email: str
    role: str = "analyst"
    active: bool = True
