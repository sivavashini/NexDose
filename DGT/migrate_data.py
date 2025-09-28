"""
Data Migration Script for ArangoDB to MongoDB
This script helps migrate data from ArangoDB to MongoDB.
"""

import os
import sys
from dotenv import load_dotenv
from pymongo import MongoClient
from arango import ArangoClient

# Load environment variables
load_dotenv()

# ArangoDB configuration
ARANGO_HOST = os.getenv("ARANGO_HOST", "http://localhost:8529")
ARANGO_USERNAME = os.getenv("ARANGO_USERNAME", "root")
ARANGO_PASSWORD = os.getenv("ARANGO_PASSWORD", "openSesame")
ARANGO_DB = os.getenv("ARANGO_DB", "NexDose")

# MongoDB configuration
MONGO_URI = os.getenv("MONGO_URI", "mongodb://admin:password@localhost:27017/")
MONGO_DB = os.getenv("MONGO_DB", "drug_discovery")

def connect_arango():
    """Connect to ArangoDB and return the database instance."""
    try:
        client = ArangoClient(hosts=ARANGO_HOST)
        db = client.db(ARANGO_DB, username=ARANGO_USERNAME, password=ARANGO_PASSWORD)
        print(f"Connected to ArangoDB: {db.name}")
        return db
    except Exception as e:
        print(f"Error connecting to ArangoDB: {e}")
        sys.exit(1)

def connect_mongo():
    """Connect to MongoDB and return the database instance."""
    try:
        client = MongoClient(MONGO_URI)
        db = client[MONGO_DB]
        # Test connection
        client.admin.command('ping')
        print(f"Connected to MongoDB: {MONGO_DB}")
        return db
    except Exception as e:
        print(f"Error connecting to MongoDB: {e}")
        sys.exit(1)

def migrate_drugs(arango_db, mongo_db):
    """Migrate drug data from ArangoDB to MongoDB."""
    print("Migrating drugs...")
    
    # Get MongoDB collections
    drug_collection = mongo_db['drug']
    
    # Get ArangoDB collections
    arango_drug_collection = arango_db.collection('drug')
    
    # Get all drugs from ArangoDB
    cursor = arango_drug_collection.all()
    drugs = list(cursor)
    
    # Insert drugs into MongoDB
    for drug in drugs:
        # Convert ArangoDB document to MongoDB document
        mongo_doc = {
            "_key": drug["_key"],
            "accession": drug.get("accession", ""),
            "drug_name": drug.get("drug_name", ""),
            "cas": drug.get("cas", ""),
            "unii": drug.get("unii", ""),
            "synonym": drug.get("synonym", ""),
            "key": drug.get("key", ""),
            "chembl": drug.get("chembl", ""),
            "smiles": drug.get("smiles", ""),
            "inchi": drug.get("inchi", ""),
            "generated": drug.get("generated", False),
            "embedding": drug.get("embedding", None)
        }
        
        # Check if drug already exists in MongoDB
        existing = drug_collection.find_one({"_key": drug["_key"]})
        if existing:
            # Update existing document
            drug_collection.update_one({"_key": drug["_key"]}, {"$set": mongo_doc})
        else:
            # Insert new document
            drug_collection.insert_one(mongo_doc)
    
    print(f"Migrated {len(drugs)} drugs to MongoDB")

def migrate_proteins(arango_db, mongo_db):
    """Migrate protein data from ArangoDB to MongoDB."""
    print("Migrating proteins...")
    
    # Get MongoDB collections
    protein_collection = mongo_db['protein']
    
    # Get ArangoDB collections
    arango_protein_collection = arango_db.collection('protein')
    
    # Get all proteins from ArangoDB
    cursor = arango_protein_collection.all()
    proteins = list(cursor)
    
    # Insert proteins into MongoDB
    for protein in proteins:
        # Convert ArangoDB document to MongoDB document
        mongo_doc = {
            "_key": protein["_key"],
            "sequence": protein.get("sequence", ""),
            "name": protein.get("name", ""),
            "function": protein.get("function", "")
        }
        
        # Check if protein already exists in MongoDB
        existing = protein_collection.find_one({"_key": protein["_key"]})
        if existing:
            # Update existing document
            protein_collection.update_one({"_key": protein["_key"]}, {"$set": mongo_doc})
        else:
            # Insert new document
            protein_collection.insert_one(mongo_doc)
    
    print(f"Migrated {len(proteins)} proteins to MongoDB")

def migrate_relationships(arango_db, mongo_db):
    """Migrate drug-protein relationships from ArangoDB to MongoDB."""
    print("Migrating drug-protein relationships...")
    
    # Get MongoDB collections
    drug_collection = mongo_db['drug']
    protein_collection = mongo_db['protein']
    drug_protein_collection = mongo_db['drug_protein']
    
    # Get ArangoDB collections
    arango_edge_collection = arango_db.collection('drug-protein')
    
    # Get all edges from ArangoDB
    cursor = arango_edge_collection.all()
    edges = list(cursor)
    
    # Insert edges into MongoDB
    for edge in edges:
        # Extract drug and protein keys from edge
        drug_key = edge["_from"].split("/")[1]
        protein_key = edge["_to"].split("/")[1]
        
        # Find drug and protein in MongoDB
        drug = drug_collection.find_one({"_key": drug_key})
        protein = protein_collection.find_one({"_key": protein_key})
        
        if drug and protein:
            # Create relationship document
            relationship = {
                "drug_id": str(drug["_id"]),
                "protein_id": str(protein["_id"]),
                "drug_key": drug_key,
                "protein_key": protein_key,
                "type": edge.get("type", "interacts"),
                "score": edge.get("score", 1.0),
                "generated": edge.get("generated", False)
            }
            
            # Check if relationship already exists
            existing = drug_protein_collection.find_one({
                "drug_id": relationship["drug_id"],
                "protein_id": relationship["protein_id"]
            })
            
            if existing:
                # Update existing relationship
                drug_protein_collection.update_one(
                    {
                        "drug_id": relationship["drug_id"],
                        "protein_id": relationship["protein_id"]
                    },
                    {"$set": relationship}
                )
            else:
                # Insert new relationship
                drug_protein_collection.insert_one(relationship)
    
    print(f"Migrated {len(edges)} drug-protein relationships to MongoDB")

def main():
    """Main function to run the migration."""
    print("Starting ArangoDB to MongoDB migration...")
    
    # Connect to databases
    arango_db = connect_arango()
    mongo_db = connect_mongo()
    
    # Migrate data
    migrate_drugs(arango_db, mongo_db)
    migrate_proteins(arango_db, mongo_db)
    migrate_relationships(arango_db, mongo_db)
    
    print("Migration completed successfully!")

if __name__ == "__main__":
    main()
