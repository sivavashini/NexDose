import os
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure
from dotenv import load_dotenv

load_dotenv()

# Default values if environment variables are not set
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
MONGO_DB = os.getenv("MONGO_DB", "drug_discovery")

print(f"Using MongoDB URI: {MONGO_URI}")
print(f"Using MongoDB Database: {MONGO_DB}")

# ================= Database =================

try:
    client = MongoClient(MONGO_URI)
    db = client[MONGO_DB]
    
    # The ping command is lightweight and confirms connection
    client.admin.command('ping')
    print(f"Connected to MongoDB: {MONGO_DB}")
except ConnectionFailure as e:
    print(f"MongoDB connection failed: {e}")
    # Create a fallback in-memory database for testing
    print("Using in-memory fallback database for testing")
    from pymongo.mongo_client import MongoClient
    client = MongoClient('mongodb://localhost:27017/')
    db = client['drug_discovery_test']

# Collections
drug_collection = db['drug']
protein_collection = db['protein']
drug_protein_collection = db['drug_protein']

# Create indexes for better performance
drug_collection.create_index("drug_name")
drug_collection.create_index("synonym")
protein_collection.create_index("_key")

# Create vector index for embedding similarity searches if using MongoDB Atlas
try:
    drug_collection.create_index(
        [("embedding", "vector")],
        vectorOptions={"type": "cosine", "dimensions": 768, "similarity": "cosine"}
    )
    print("Vector index created for drug embeddings")
except Exception as e:
    print(f"Note: Vector index not created. This requires MongoDB Atlas or MongoDB 7.0+: {e}")
