import os
from qdrant_client import QdrantClient
from qdrant_client.models import Filter

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "chunks")

def main():
    print(f"Conectando a Qdrant en {QDRANT_URL}...")
    client = QdrantClient(url=QDRANT_URL)
    
    collection_info = client.get_collection(QDRANT_COLLECTION)
    print(f"Colección actual '{QDRANT_COLLECTION}' tiene {collection_info.points_count} puntos.")
    
    print("Purgando todos los puntos...")
    res = client.delete(
        collection_name=QDRANT_COLLECTION,
        points_selector=Filter()
    )
    
    # Dar tiempo a Qdrant para procesar
    import time
    time.sleep(1)
    
    collection_info = client.get_collection(QDRANT_COLLECTION)
    print(f"Colección '{QDRANT_COLLECTION}' purgada. Puntos restantes: {collection_info.points_count}")

if __name__ == "__main__":
    main()
