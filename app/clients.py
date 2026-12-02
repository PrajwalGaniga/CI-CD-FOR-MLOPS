"""Client factories and bootstrap helpers for Azurite Blob Storage and Cosmos DB Emulator."""

from azure.cosmos import CosmosClient, PartitionKey
from azure.storage.blob import BlobServiceClient
from fastapi import HTTPException

from app.config import settings


def get_blob_service_client() -> BlobServiceClient:
    """Create a BlobServiceClient pointing at Azurite."""
    return BlobServiceClient.from_connection_string(settings.azure_storage_connection_string)


def get_cosmos_client() -> CosmosClient:
    """Create a CosmosClient pointing at the local Cosmos DB vnext-latest HTTP emulator."""
    return CosmosClient(
        url=settings.cosmos_endpoint,
        credential=settings.cosmos_key,
        connection_verify=False,
    )


def ensure_blob_container(layer: str):
    """Return an Azurite ContainerClient for the requested Medallion layer, creating it if needed."""
    try:
        container_name = settings.layer_container(layer)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        service = get_blob_service_client()
        container = service.get_container_client(container_name)
        if not container.exists():
            container.create_container()
        return container
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Azurite Blob Storage unavailable at '{settings.azure_storage_connection_string}': {exc}",
        ) from exc


def ensure_cosmos_containers():
    """Ensure Cosmos DB database and both containers (gold_demand_summary, users) exist."""
    try:
        client = get_cosmos_client()
        db = client.create_database_if_not_exists(id=settings.cosmos_database)
        gold_container = db.create_container_if_not_exists(
            id=settings.cosmos_container,
            partition_key=PartitionKey(path="/store_nbr"),
        )
        users_container = db.create_container_if_not_exists(
            id=settings.cosmos_users_container,
            partition_key=PartitionKey(path="/id"),
        )
        return db, gold_container, users_container
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Cosmos DB Emulator unavailable at '{settings.cosmos_endpoint}': {exc}",
        ) from exc
