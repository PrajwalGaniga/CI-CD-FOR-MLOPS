"""Application settings loaded from environment / .env file."""

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Configuration for Azurite Blob Storage, Cosmos DB Emulator, and Medallion paths."""

    azure_storage_connection_string: str = os.getenv(
        "AZURE_STORAGE_CONNECTION_STRING",
        (
            "DefaultEndpointsProtocol=http;"
            "AccountName=devstoreaccount1;"
            "AccountKey=Eby8vdM02xNOcqFlqUwJPLlmEtlCDXJ1OUzFT50uSRZ6IFsuFq2UVErCz4I6tq/"
            "K1SZFPTOtr/KBHBeksoGMGw==;"
            "BlobEndpoint=http://127.0.0.1:10000/devstoreaccount1;"
        ),
    )
    cosmos_endpoint: str = os.getenv("COSMOS_ENDPOINT", "http://localhost:8081")
    cosmos_key: str = os.getenv(
        "COSMOS_KEY",
        "C2y6yDjf5/R+ob0N8A7Cgv30VRDJIWEHLM+4QDU5DE2nQ9nDuVTqobD4b8mGGyPMbIZnqyMsEcaGQy67XIw/Jw==",
    )
    cosmos_database: str = os.getenv("COSMOS_DATABASE", "day2_lab")
    cosmos_container: str = os.getenv("COSMOS_CONTAINER", "gold_demand_summary")
    cosmos_users_container: str = os.getenv("COSMOS_USERS_CONTAINER", "users")

    bronze_container: str = os.getenv("BRONZE_CONTAINER", "bronze")
    silver_container: str = os.getenv("SILVER_CONTAINER", "silver")
    gold_container: str = os.getenv("GOLD_CONTAINER", "gold")

    dataset_dir: str = os.getenv("DATASET_DIR", "dataset")
    local_lake_dir: str = os.getenv("LOCAL_LAKE_DIR", "medallion")

    def layer_container(self, layer: str) -> str:
        """Map Medallion layer name to its Azurite container name."""
        mapping = {
            "bronze": self.bronze_container,
            "silver": self.silver_container,
            "gold": self.gold_container,
        }
        if layer not in mapping:
            raise ValueError(f"Unsupported medallion layer '{layer}'. Expected one of {list(mapping)}.")
        return mapping[layer]


settings = Settings()
