"""
Seed MongoDB with minimal sample data for NexDose stats.
Uses env vars MONGO_URI and MONGO_DB.
"""

import os
from dotenv import load_dotenv
from pymongo import MongoClient


def main():
    load_dotenv()
    mongo_uri = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
    mongo_db = os.getenv("MONGO_DB", "drug_discovery")

    client = MongoClient(mongo_uri)
    db = client[mongo_db]

    drug_col = db["drug"]
    protein_col = db["protein"]
    dp_col = db["drug_protein"]

    # Sample drugs
    drugs = [
        {
            "_key": "DB001",
            "drug_name": "Aspirin",
            "synonym": "Acetylsalicylic acid",
            "smiles": "CC(=O)OC1=CC=CC=C1C(=O)O",
        },
        {
            "_key": "DB002",
            "drug_name": "Ibuprofen",
            "synonym": "Iso-butyrylphenylpropionic acid",
            "smiles": "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O",
        },
    ]

    for d in drugs:
        drug_col.update_one({"_key": d["_key"]}, {"$set": d}, upsert=True)

    # Sample proteins
    proteins = [
        {
            "_key": "P001",
            "name": "Cyclooxygenase-1",
            "sequence": "MEEPQSDPSV...",  # truncated
            "function": "Catalyzes prostaglandin biosynthesis",
        },
        {
            "_key": "P002",
            "name": "Cyclooxygenase-2",
            "sequence": "MVHLTPEEKS...",  # truncated
            "function": "Inducible enzyme in inflammation",
        },
    ]

    for p in proteins:
        protein_col.update_one({"_key": p["_key"]}, {"$set": p}, upsert=True)

    # Sample drug-protein relationships
    relationships = [
        {
            "drug_key": "DB001",
            "protein_key": "P001",
            "type": "inhibits",
            "score": 0.92,
            "generated": False,
        },
        {
            "drug_key": "DB002",
            "protein_key": "P002",
            "type": "inhibits",
            "score": 0.88,
            "generated": False,
        },
    ]

    for r in relationships:
        dp_col.insert_one(r)

    print("Seeding complete.")
    print(
        {
            "drugs": drug_col.count_documents({}),
            "proteins": protein_col.count_documents({}),
            "interactions": dp_col.count_documents({}),
        }
    )


if __name__ == "__main__":
    main()