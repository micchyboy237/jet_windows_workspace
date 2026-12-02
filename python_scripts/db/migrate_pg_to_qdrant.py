import psycopg
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    OptimizersConfigDiff
)
import logging
import sys
from typing import List, Dict, Any

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# --- CONFIGURATION ---
PG_CONNECTION_STRING = "postgresql://jethroestrada:@localhost:5432/missav_db1"
QDRANT_URL = "http://192.168.68.150:6333"
BATCH_SIZE = 500

# Define collections to migrate based on schema
COLLECTIONS_CONFIG = {
    "topics": {
        "table": "public.topics",
        "vector_column": "embedding",
        "vector_size": 768,
        "distance": Distance.COSINE,
        # Columns to include in payload (excluding id and embedding)
        "payload_columns": ["run_id", "topic_id", "name", "representative_doc_count"]
    },
    "videos": {
        "table": "public.videos",
        "vector_column": "embedding",
        "vector_size": 768,
        "distance": Distance.COSINE,
        # Columns to include in payload
        "payload_columns": ["url", "code", "episode", "video_id", "title", "thumbnail", "preview", "details", "release_date", "genres"]
    }
}

def get_pg_connection():
    """Establish connection to PostgreSQL using psycopg v3."""
    try:
        conn = psycopg.connect(PG_CONNECTION_STRING)
        logger.info("Connected to PostgreSQL successfully.")
        return conn
    except Exception as e:
        logger.error(f"Failed to connect to PostgreSQL: {e}")
        sys.exit(1)

def get_qdrant_client():
    """Establish connection to Qdrant."""
    try:
        client = QdrantClient(url=QDRANT_URL)
        # Check connectivity
        client.get_collections()
        logger.info("Connected to Qdrant successfully.")
        return client
    except Exception as e:
        logger.error(f"Failed to connect to Qdrant: {e}")
        sys.exit(1)

def create_collection_if_not_exists(client: QdrantClient, collection_name: str, vector_size: int, distance: Distance):
    """Create a Qdrant collection if it doesn't already exist."""
    try:
        collection_info = client.get_collection(collection_name)
        logger.info(f"Collection '{collection_name}' already exists. Skipping creation.")
    except Exception:
        logger.info(f"Creating collection '{collection_name}'...")
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=vector_size,
                distance=distance
            ),
            optimizers_config=OptimizersConfigDiff(
                indexing_threshold=0  # Disable indexing during bulk load for speed
            )
        )
        logger.info(f"Collection '{collection_name}' created.")

def fetch_data_batch(cursor, table: str, payload_columns: List[str], offset: int, limit: int):
    """Fetch a batch of data from PostgreSQL."""
    # Construct SELECT query dynamically
    cols = ", ".join(payload_columns)
    query = f"""
        SELECT id, embedding, {cols} 
        FROM {table} 
        WHERE embedding IS NOT NULL 
        ORDER BY id 
        LIMIT %s OFFSET %s
    """
    
    cursor.execute(query, (limit, offset))
    return cursor.fetchall()

def convert_row_to_point(row, payload_columns: List[str]) -> PointStruct:
    """Convert a PostgreSQL row to a Qdrant PointStruct."""
    # Row structure: (id, embedding, col1, col2, ...)
    pg_id = row[0]
    embedding = row[1]
    
    # Handle UUIDs: Qdrant IDs can be strings or integers. 
    # We'll use the string representation of the UUID.
    point_id = str(pg_id)
    
    # Handle Vector: psycopg returns array.array or list for vector types
    # Ensure it's a list of floats
    if hasattr(embedding, 'tolist'):
        vector = embedding.tolist()
    else:
        vector = list(embedding)
        
    # Build Payload
    payload = {}
    for i, col_name in enumerate(payload_columns):
        # Index offset is 2 because 0=id, 1=embedding
        value = row[i + 2]
        
        # Handle specific types for JSON compatibility
        if hasattr(value, 'isoformat'): # datetime/timestamp
            payload[col_name] = value.isoformat()
        elif isinstance(value, list): # arrays (like genres)
            payload[col_name] = value
        else:
            payload[col_name] = value
            
    return PointStruct(
        id=point_id,
        vector=vector,
        payload=payload
    )

def migrate_collection(pg_conn, qdrant_client, config: Dict[str, Any]):
    """Main migration logic for a single collection."""
    collection_name = config["table"].split(".")[-1] # e.g., "topics"
    table = config["table"]
    vector_size = config["vector_size"]
    distance = config["distance"]
    payload_columns = config["payload_columns"]
    
    logger.info(f"--- Starting Migration for '{collection_name}' ---")
    
    # 1. Create Collection
    create_collection_if_not_exists(qdrant_client, collection_name, vector_size, distance)
    
    # 2. Fetch and Upload Data
    with pg_conn.cursor() as cur:
        # Get total count for progress tracking
        cur.execute(f"SELECT COUNT(*) FROM {table} WHERE embedding IS NOT NULL")
        total_rows = cur.fetchone()[0]
        logger.info(f"Total rows with embeddings in '{table}': {total_rows}")
        
        if total_rows == 0:
            logger.warning(f"No embeddings found in '{table}'. Skipping.")
            return

        offset = 0
        processed_count = 0
        
        while True:
            rows = fetch_data_batch(cur, table, payload_columns, offset, BATCH_SIZE)
            if not rows:
                break
                
            points = []
            for row in rows:
                try:
                    point = convert_row_to_point(row, payload_columns)
                    points.append(point)
                except Exception as e:
                    logger.error(f"Error converting row {row[0]}: {e}")
                    continue
            
            if points:
                try:
                    qdrant_client.upsert(
                        collection_name=collection_name,
                        points=points,
                        wait=True
                    )
                    processed_count += len(points)
                    logger.info(f"Migrated {processed_count}/{total_rows} rows for '{collection_name}'")
                except Exception as e:
                    logger.error(f"Error upserting batch to Qdrant: {e}")
            
            offset += BATCH_SIZE
            
    logger.info(f"--- Completed Migration for '{collection_name}' ---")

def main():
    pg_conn = None
    try:
        pg_conn = get_pg_connection()
        qdrant_client = get_qdrant_client()
        
        for coll_name, config in COLLECTIONS_CONFIG.items():
            migrate_collection(pg_conn, qdrant_client, config)
            
        logger.info("All migrations completed successfully!")
        
    except Exception as e:
        logger.error(f"Migration failed: {e}")
        raise
    finally:
        if pg_conn:
            pg_conn.close()
            logger.info("PostgreSQL connection closed.")

if __name__ == "__main__":
    main()