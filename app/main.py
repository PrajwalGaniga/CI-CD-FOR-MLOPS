"""FastAPI entrypoint for Medallion Ingestion & Serving (Azurite Blob + Cosmos DB Emulator)."""

from fastapi import FastAPI

from app.clients import get_blob_service_client, get_cosmos_client
from app.config import settings
from app.routers import blob_routes, cosmos_routes

app = FastAPI(
    title="Store Sales Medallion MLOps API",
    version="1.0.0",
    description=(
        "Ingestion and serving endpoints for the Store Sales Medallion architecture "
        "(Bronze/Silver/Gold on Azurite Blob Storage + Gold demand summaries & users on Cosmos DB Emulator)."
    ),
)

app.include_router(blob_routes.router)
app.include_router(cosmos_routes.router)


@app.get("/health", tags=["Health"])
def health_check():
    """Check connectivity to Azurite Blob Storage and Cosmos DB Emulator."""
    azurite_status = {"reachable": False}
    cosmos_status = {"reachable": False}

    try:
        blob_client = get_blob_service_client()
        containers = [c["name"] for c in blob_client.list_containers()]
        azurite_status = {"reachable": True, "containers": containers}
    except Exception as exc:
        azurite_status = {"reachable": False, "error": str(exc)}

    try:
        cosmos_client = get_cosmos_client()
        dbs = [d["id"] for d in cosmos_client.list_databases()]
        cosmos_status = {"reachable": True, "endpoint": settings.cosmos_endpoint, "databases": dbs}
    except Exception as exc:
        cosmos_status = {"reachable": False, "endpoint": settings.cosmos_endpoint, "error": str(exc)}

    return {
        "status": "ok" if (azurite_status["reachable"] and cosmos_status["reachable"]) else "degraded",
        "azurite_blob": azurite_status,
        "cosmos_db": cosmos_status,
    }
