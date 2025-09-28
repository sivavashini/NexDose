"""
Test script to verify MongoDB connection
"""
import os
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Default values if environment variables are not set
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
MONGO_DB = os.getenv("MONGO_DB", "drug_discovery")

print(f"Using MongoDB URI: {MONGO_URI}")
print(f"Using MongoDB Database: {MONGO_DB}")

try:
    # Connect to MongoDB
    client = MongoClient(MONGO_URI)
    db = client[MONGO_DB]
    
    # Test connection
    client.admin.command('ping')
    print(f"Successfully connected to MongoDB: {MONGO_DB}")
    
    # Create test collections
    drug_collection = db['drug']
    protein_collection = db['protein']
    drug_protein_collection = db['drug_protein']
    
    # Insert test documents
    test_drug = {
        "_key": "TEST001",
        "drug_name": "Test Drug",
        "smiles": "CC(=O)OC1=CC=CC=C1C(=O)O",
        "generated": False
    }
    
    test_protein = {
        "_key": "1ABC",
        "name": "Test Protein"
    }
    
    # Check if test documents already exist
    existing_drug = drug_collection.find_one({"_key": "TEST001"})
    if not existing_drug:
        drug_result = drug_collection.insert_one(test_drug)
        print(f"Inserted test drug with ID: {drug_result.inserted_id}")
    else:
        print("Test drug already exists")
    
    existing_protein = protein_collection.find_one({"_key": "1ABC"})
    if not existing_protein:
        protein_result = protein_collection.insert_one(test_protein)
        print(f"Inserted test protein with ID: {protein_result.inserted_id}")
    else:
        print("Test protein already exists")
    
    # Test relationship
    if existing_drug and existing_protein:
        drug_id = str(existing_drug["_id"])
        protein_id = str(existing_protein["_id"])
    else:
        drug_id = str(drug_collection.find_one({"_key": "TEST001"})["_id"])
        protein_id = str(protein_collection.find_one({"_key": "1ABC"})["_id"])
    
    # Check if relationship already exists
    existing_relationship = drug_protein_collection.find_one({
        "drug_id": drug_id,
        "protein_id": protein_id
    })
    
    if not existing_relationship:
        relationship = {
            "drug_id": drug_id,
            "protein_id": protein_id,
            "drug_key": "TEST001",
            "protein_key": "1ABC",
            "type": "test",
            "score": 0.95
        }
        relationship_result = drug_protein_collection.insert_one(relationship)
        print(f"Inserted test relationship with ID: {relationship_result.inserted_id}")
    else:
        print("Test relationship already exists")
    
    # Test query
    print("\nTest Queries:")
    
    # Query drug by name
    drug_query = drug_collection.find_one({"drug_name": "Test Drug"})
    print(f"Drug query result: {drug_query}")
    
    # Query protein by key
    protein_query = protein_collection.find_one({"_key": "1ABC"})
    print(f"Protein query result: {protein_query}")
    
    # Query relationship
    relationship_query = drug_protein_collection.find_one({
        "drug_key": "TEST001",
        "protein_key": "1ABC"
    })
    print(f"Relationship query result: {relationship_query}")
    
    print("\nMongoDB test completed successfully!")
    
except ConnectionFailure as e:
    print(f"MongoDB connection failed: {e}")
except Exception as e:
    print(f"Error during MongoDB test: {e}")
