"""FastAPI routes for Cosmos DB Emulator (Gold demand summaries & Users)."""

import io
import os
import pandas as pd
from azure.cosmos.exceptions import CosmosResourceNotFoundError
from fastapi import APIRouter, HTTPException, Query

from app.clients import ensure_blob_container, ensure_cosmos_containers
from app.config import settings
from app.schemas import GoldDemandBatchRequest, UserCreate

router = APIRouter(prefix="/api/v1/cosmos", tags=["Cosmos DB Emulator"])


@router.post("/init")
def initialize_cosmos():
    """Initialize the Cosmos DB database ('day2_lab') and containers ('gold_demand_summary', 'users')."""
    ensure_cosmos_containers()
    return {
        "status": "initialized",
        "database": settings.cosmos_database,
        "containers": [settings.cosmos_container, settings.cosmos_users_container],
    }


@router.post("/gold-demand/ingest")
def ingest_gold_demand(payload: GoldDemandBatchRequest):
    """Upsert a batch of Gold demand summary documents into Cosmos DB."""
    _, gold_container, _ = ensure_cosmos_containers()
    upserted = 0
    for rec in payload.records:
        doc = rec.model_dump()
        extra = doc.pop("extra", {})
        doc.update(extra)
        gold_container.upsert_item(doc)
        upserted += 1
    return {
        "database": settings.cosmos_database,
        "container": settings.cosmos_container,
        "upserted_count": upserted,
    }


@router.post("/gold-demand/ingest-from-gold")
def ingest_gold_demand_from_gold_layer(
    blob_name: str = Query(default="gold_demand_summary.parquet", description="Blob inside 'gold' container"),
    limit: int | None = Query(default=500, ge=1, le=50000, description="Max rows to upsert per call"),
    prefer_local_fallback: bool = Query(default=True, description="Fallback to local medallion/gold file if blob missing"),
):
    """Read Gold demand summary Parquet/CSV from the Gold Blob layer and upsert into Cosmos DB."""
    _, gold_container, _ = ensure_cosmos_containers()
    df = None
    source_used = None

    try:
        blob_container = ensure_blob_container("gold")
        blob_client = blob_container.get_blob_client(blob_name)
        if blob_client.exists():
            raw_bytes = blob_client.download_blob().readall()
            buf = io.BytesIO(raw_bytes)
            df = pd.read_parquet(buf) if blob_name.endswith(".parquet") else pd.read_csv(buf)
            source_used = f"azurite://gold/{blob_name}"
    except HTTPException:
        if not prefer_local_fallback:
            raise

    if df is None and prefer_local_fallback:
        local_path = os.path.join(settings.local_lake_dir, "gold", os.path.basename(blob_name))
        if os.path.exists(local_path):
            df = pd.read_parquet(local_path) if local_path.endswith(".parquet") else pd.read_csv(local_path)
            source_used = local_path

    if df is None:
        raise HTTPException(
            status_code=404,
            detail=f"Could not find '{blob_name}' in Azurite gold container or local '{settings.local_lake_dir}/gold/'.",
        )

    if limit is not None:
        df = df.head(limit)

    records = df.to_dict(orient="records")
    for idx, rec in enumerate(records):
        rec["store_nbr"] = int(rec["store_nbr"])
        rec["date"] = str(rec["date"])[:10]
        rec.setdefault("id", f"{rec['date']}_store-{rec['store_nbr']}_{rec.get('family', idx)}")
        for k, v in list(rec.items()):
            if pd.isna(v):
                rec[k] = None
        gold_container.upsert_item(rec)

    return {
        "source": source_used,
        "database": settings.cosmos_database,
        "container": settings.cosmos_container,
        "upserted_count": len(records),
    }


@router.get("/gold-demand")
def query_gold_demand(
    store_nbr: int | None = Query(default=None),
    family: str | None = Query(default=None),
    date: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=1000),
):
    """Query Gold demand summaries stored in Cosmos DB with optional filters."""
    _, gold_container, _ = ensure_cosmos_containers()
    clauses = []
    params = []
    if store_nbr is not None:
        clauses.append("c.store_nbr = @store_nbr")
        params.append({"name": "@store_nbr", "value": store_nbr})
    if family is not None:
        clauses.append("c.family = @family")
        params.append({"name": "@family", "value": family})
    if date is not None:
        clauses.append("c.date = @date")
        params.append({"name": "@date", "value": date})

    where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    query = f"SELECT TOP @limit * FROM c{where_sql}"
    params.append({"name": "@limit", "value": limit})

    items = list(
        gold_container.query_items(
            query=query,
            parameters=params,
            enable_cross_partition_query=True,
        )
    )
    return {"count": len(items), "items": items}


@router.post("/users")
def upsert_user(user: UserCreate):
    """Create or update a user document in the Cosmos DB 'users' container."""
    _, _, users_container = ensure_cosmos_containers()
    doc = user.model_dump()
    saved = users_container.upsert_item(doc)
    return saved


@router.get("/users")
def list_users(limit: int = Query(default=100, ge=1, le=1000)):
    """List user documents from the Cosmos DB 'users' container."""
    _, _, users_container = ensure_cosmos_containers()
    items = list(
        users_container.query_items(
            query="SELECT TOP @limit * FROM c",
            parameters=[{"name": "@limit", "value": limit}],
            enable_cross_partition_query=True,
        )
    )
    return {"count": len(items), "items": items}


@router.get("/users/{user_id}")
def get_user(user_id: str):
    """Fetch a single user document by ID."""
    _, _, users_container = ensure_cosmos_containers()
    try:
        return users_container.read_item(item=user_id, partition_key=user_id)
    except CosmosResourceNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"User '{user_id}' not found.") from exc


@router.delete("/users/{user_id}")
def delete_user(user_id: str):
    """Delete a user document by ID."""
    _, _, users_container = ensure_cosmos_containers()
    try:
        users_container.delete_item(item=user_id, partition_key=user_id)
        return {"deleted": True, "id": user_id}
    except CosmosResourceNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"User '{user_id}' not found.") from exc
