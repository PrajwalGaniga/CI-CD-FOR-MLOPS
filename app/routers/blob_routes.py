"""FastAPI routes for Medallion Blob Storage (Bronze / Silver / Gold) on Azurite."""

import os
from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse

from app.clients import ensure_blob_container
from app.config import settings
from app.schemas import BlobItemInfo, BronzeIngestRequest, MedallionLayer

router = APIRouter(prefix="/api/v1/blobs", tags=["Azurite Medallion Blobs"])


@router.post("/bronze/ingest-dataset")
def ingest_dataset_to_bronze(payload: BronzeIngestRequest | None = None):
    """Stream raw CSV files from local dataset/ directory into the Azurite 'bronze' container."""
    payload = payload or BronzeIngestRequest()
    if not os.path.isdir(settings.dataset_dir):
        raise HTTPException(status_code=404, detail=f"Dataset directory '{settings.dataset_dir}' not found.")

    available = sorted(f for f in os.listdir(settings.dataset_dir) if f.endswith(".csv"))
    target_files = payload.files if payload.files is not None else available
    missing = [f for f in target_files if f not in available]
    if missing:
        raise HTTPException(status_code=404, detail=f"Requested CSV files not found in '{settings.dataset_dir}': {missing}")

    container = ensure_blob_container("bronze")
    prefix = payload.prefix.strip("/")
    uploaded = []
    for fname in target_files:
        fpath = os.path.join(settings.dataset_dir, fname)
        blob_name = f"{prefix}/{fname}" if prefix else fname
        with open(fpath, "rb") as stream:
            container.upload_blob(name=blob_name, data=stream, overwrite=True)
        uploaded.append({"file": fname, "blob_name": blob_name, "size_bytes": os.path.getsize(fpath)})

    return {
        "layer": "bronze",
        "container": settings.bronze_container,
        "uploaded_count": len(uploaded),
        "uploaded": uploaded,
    }


@router.post("/{layer}/upload")
async def upload_blob(
    layer: MedallionLayer,
    file: UploadFile = File(...),
    prefix: str = Query(default="", description="Optional virtual folder prefix inside the container."),
):
    """Upload a file directly into the bronze, silver, or gold Azurite container."""
    container = ensure_blob_container(layer)
    clean_prefix = prefix.strip("/")
    blob_name = f"{clean_prefix}/{file.filename}" if clean_prefix else (file.filename or "upload.bin")
    data = await file.read()
    container.upload_blob(name=blob_name, data=data, overwrite=True)
    return {
        "layer": layer,
        "container": settings.layer_container(layer),
        "blob_name": blob_name,
        "size_bytes": len(data),
    }


@router.get("/{layer}", response_model=list[BlobItemInfo])
def list_blobs(layer: MedallionLayer, prefix: str | None = Query(default=None)):
    """List blobs stored inside the requested Medallion layer container."""
    container = ensure_blob_container(layer)
    items = []
    for blob in container.list_blobs(name_starts_with=prefix):
        content_type = blob.content_settings.content_type if blob.content_settings else None
        last_mod = blob.last_modified.isoformat() if blob.last_modified else None
        items.append(
            BlobItemInfo(
                name=blob.name,
                size_bytes=int(blob.size or 0),
                content_type=content_type,
                last_modified=last_mod,
            )
        )
    return items


@router.get("/{layer}/download/{blob_name:path}")
def download_blob(layer: MedallionLayer, blob_name: str):
    """Stream a blob from the bronze, silver, or gold Azurite container."""
    container = ensure_blob_container(layer)
    blob_client = container.get_blob_client(blob_name)
    if not blob_client.exists():
        raise HTTPException(status_code=404, detail=f"Blob '{blob_name}' not found in '{layer}' container.")
    downloader = blob_client.download_blob()
    return StreamingResponse(
        downloader.chunks(),
        media_type="application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="{os.path.basename(blob_name)}"'},
    )


@router.delete("/{layer}/{blob_name:path}")
def delete_blob(layer: MedallionLayer, blob_name: str):
    """Delete a blob from the requested Medallion layer container."""
    container = ensure_blob_container(layer)
    blob_client = container.get_blob_client(blob_name)
    if not blob_client.exists():
        raise HTTPException(status_code=404, detail=f"Blob '{blob_name}' not found in '{layer}' container.")
    blob_client.delete_blob()
    return {"deleted": True, "layer": layer, "blob_name": blob_name}
