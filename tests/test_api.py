"""CI-safe FastAPI tests for Medallion Blob (Azurite) and Cosmos DB routes."""

import io
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import pandas as pd
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import app

client = TestClient(app)


def test_health_ok_and_degraded_modes():
    with patch("app.main.get_blob_service_client", side_effect=ConnectionError("no azurite")), patch(
        "app.main.get_cosmos_client", side_effect=ConnectionError("no cosmos")
    ):
        degraded = client.get("/health")
    assert degraded.status_code == 200
    assert degraded.json()["status"] == "degraded"

    fake_blob_svc = MagicMock()
    fake_blob_svc.list_containers.return_value = [{"name": "bronze"}, {"name": "silver"}, {"name": "gold"}]
    fake_cosmos = MagicMock()
    fake_cosmos.list_databases.return_value = [{"id": "day2_lab"}]
    with patch("app.main.get_blob_service_client", return_value=fake_blob_svc), patch(
        "app.main.get_cosmos_client", return_value=fake_cosmos
    ):
        healthy = client.get("/health")
    assert healthy.status_code == 200
    assert healthy.json()["status"] == "ok"
    assert healthy.json()["azurite_blob"]["containers"] == ["bronze", "silver", "gold"]


def test_bronze_ingest_dataset_from_tmp_dir(tmp_path, monkeypatch):
    ds_dir = tmp_path / "dataset"
    ds_dir.mkdir()
    (ds_dir / "stores.csv").write_text("store_nbr,city\n1,Quito\n", encoding="utf-8")
    (ds_dir / "oil.csv").write_text("date,dcoilwtico\n2017-08-16,47.5\n", encoding="utf-8")

    monkeypatch.setattr("app.routers.blob_routes.settings", Settings(dataset_dir=str(ds_dir)))
    fake_container = MagicMock()

    with patch("app.routers.blob_routes.ensure_blob_container", return_value=fake_container):
        resp = client.post("/api/v1/blobs/bronze/ingest-dataset")
    assert resp.status_code == 200
    body = resp.json()
    assert body["layer"] == "bronze"
    assert body["uploaded_count"] == 2
    assert fake_container.upload_blob.call_count == 2


def test_blob_upload_list_download_delete():
    fake_container = MagicMock()
    fake_blob = SimpleNamespace(
        name="raw/sample.csv",
        size=8,
        content_settings=SimpleNamespace(content_type="text/csv"),
        last_modified=None,
    )
    fake_container.list_blobs.return_value = [fake_blob]

    fake_blob_client = MagicMock()
    fake_blob_client.exists.return_value = True
    fake_blob_client.download_blob.return_value.chunks.return_value = iter([b"a,b\n1,2\n"])
    fake_container.get_blob_client.return_value = fake_blob_client

    with patch("app.routers.blob_routes.ensure_blob_container", return_value=fake_container):
        up = client.post(
            "/api/v1/blobs/bronze/upload?prefix=raw",
            files={"file": ("sample.csv", b"a,b\n1,2\n", "text/csv")},
        )
        assert up.status_code == 200
        assert up.json()["blob_name"] == "raw/sample.csv"

        ls = client.get("/api/v1/blobs/bronze")
        assert ls.status_code == 200
        assert ls.json()[0]["name"] == "raw/sample.csv"

        dl = client.get("/api/v1/blobs/bronze/download/raw/sample.csv")
        assert dl.status_code == 200
        assert dl.content == b"a,b\n1,2\n"

        rm = client.delete("/api/v1/blobs/bronze/raw/sample.csv")
        assert rm.status_code == 200
        assert rm.json()["deleted"] is True


def test_blob_invalid_layer_rejected():
    resp = client.get("/api/v1/blobs/platinum")
    assert resp.status_code == 422


def test_cosmos_init_gold_and_users_crud():
    fake_gold = MagicMock()
    fake_gold.query_items.return_value = [
        {"id": "2017-08-16_store-1_GROCERY I", "date": "2017-08-16", "store_nbr": 1, "predicted_sales": 123.4}
    ]
    fake_users = MagicMock()
    user_doc = {"id": "u1", "username": "prajwal", "email": "prajwal@example.com", "role": "analyst", "active": True}
    fake_users.upsert_item.return_value = user_doc
    fake_users.read_item.return_value = user_doc
    fake_users.query_items.return_value = [user_doc]

    with patch("app.routers.cosmos_routes.ensure_cosmos_containers", return_value=(MagicMock(), fake_gold, fake_users)):
        init_resp = client.post("/api/v1/cosmos/init")
        assert init_resp.status_code == 200
        assert init_resp.json()["status"] == "initialized"

        ing = client.post(
            "/api/v1/cosmos/gold-demand/ingest",
            json={
                "records": [
                    {
                        "id": "2017-08-16_store-1_GROCERY I",
                        "date": "2017-08-16",
                        "store_nbr": 1,
                        "family": "GROCERY I",
                        "predicted_sales": 123.4,
                    }
                ]
            },
        )
        assert ing.status_code == 200
        assert ing.json()["upserted_count"] == 1

        q = client.get("/api/v1/cosmos/gold-demand?store_nbr=1")
        assert q.status_code == 200
        assert q.json()["count"] == 1

        u_post = client.post("/api/v1/cosmos/users", json={"id": "u1", "username": "prajwal", "email": "prajwal@example.com"})
        assert u_post.status_code == 200
        assert u_post.json()["id"] == "u1"

        u_get = client.get("/api/v1/cosmos/users/u1")
        assert u_get.status_code == 200

        u_list = client.get("/api/v1/cosmos/users")
        assert u_list.status_code == 200
        assert u_list.json()["count"] == 1

        u_del = client.delete("/api/v1/cosmos/users/u1")
        assert u_del.status_code == 200
        assert u_del.json()["deleted"] is True


def test_cosmos_ingest_from_gold_parquet_ci_safe(tmp_path, monkeypatch):
    gold_dir = tmp_path / "gold"
    gold_dir.mkdir()
    df = pd.DataFrame(
        [
            {"id": f"2017-08-16_store-1_FAM{i}", "date": "2017-08-16", "store_nbr": 1, "family": f"FAM{i}", "predicted_sales": 10.0 + i}
            for i in range(5)
        ]
    )
    df.to_parquet(gold_dir / "gold_demand_summary.parquet", index=False)

    monkeypatch.setattr("app.routers.cosmos_routes.settings", Settings(local_lake_dir=str(tmp_path)))
    fake_gold = MagicMock()
    fake_users = MagicMock()

    with patch("app.routers.cosmos_routes.ensure_cosmos_containers", return_value=(MagicMock(), fake_gold, fake_users)), patch(
        "app.routers.cosmos_routes.ensure_blob_container", side_effect=HTTPException(status_code=503, detail="offline")
    ):
        resp = client.post("/api/v1/cosmos/gold-demand/ingest-from-gold?limit=3&prefer_local_fallback=true")
    assert resp.status_code == 200
    assert resp.json()["upserted_count"] == 3
    assert fake_gold.upsert_item.call_count == 3


def test_cosmos_ingest_from_gold_blob_stream():
    df = pd.DataFrame(
        [{"id": "2017-08-16_store-2_DAIRY", "date": "2017-08-16", "store_nbr": 2, "family": "DAIRY", "predicted_sales": 55.5}]
    )
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)

    fake_blob_client = MagicMock()
    fake_blob_client.exists.return_value = True
    fake_blob_client.download_blob.return_value.readall.return_value = buf.getvalue()
    fake_blob_container = MagicMock()
    fake_blob_container.get_blob_client.return_value = fake_blob_client

    fake_gold = MagicMock()
    with patch("app.routers.cosmos_routes.ensure_cosmos_containers", return_value=(MagicMock(), fake_gold, MagicMock())), patch(
        "app.routers.cosmos_routes.ensure_blob_container", return_value=fake_blob_container
    ):
        resp = client.post("/api/v1/cosmos/gold-demand/ingest-from-gold?limit=10&prefer_local_fallback=false")
    assert resp.status_code == 200
    assert resp.json()["source"] == "azurite://gold/gold_demand_summary.parquet"
    assert resp.json()["upserted_count"] == 1
