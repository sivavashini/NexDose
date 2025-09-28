"""
Simple Streamlit application to test MongoDB integration
"""
import os
import streamlit as st
from pymongo import MongoClient
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Default values if environment variables are not set
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
MONGO_DB = os.getenv("MONGO_DB", "drug_discovery")

# Connect to MongoDB
@st.cache_resource
def get_database():
    try:
        client = MongoClient(MONGO_URI)
        db = client[MONGO_DB]
        # Test connection
        client.admin.command('ping')
        return db
    except Exception as e:
        st.error(f"MongoDB connection failed: {e}")
        return None

# Get database connection
db = get_database()

# Set up collections
if db:
    drug_collection = db['drug']
    protein_collection = db['protein']
    drug_protein_collection = db['drug_protein']

# Streamlit UI
st.title("Drug Discovery Toolkit - MongoDB Test")
st.write("This is a simple test application to verify MongoDB integration.")

# Display connection status
if db:
    st.success(f"Connected to MongoDB: {MONGO_DB}")
else:
    st.error("Failed to connect to MongoDB")

# Display data from MongoDB
if db:
    # Count documents in collections
    drug_count = drug_collection.count_documents({})
    protein_count = protein_collection.count_documents({})
    relationship_count = drug_protein_collection.count_documents({})
    
    st.write(f"Drug collection: {drug_count} documents")
    st.write(f"Protein collection: {protein_count} documents")
    st.write(f"Drug-Protein relationship collection: {relationship_count} documents")
    
    # Display sample data
    st.subheader("Sample Drug Data")
    sample_drug = drug_collection.find_one({})
    if sample_drug:
        # Convert ObjectId to string for display
        if "_id" in sample_drug:
            sample_drug["_id"] = str(sample_drug["_id"])
        st.json(sample_drug)
    else:
        st.write("No drug data found")
    
    # Add a test drug
    st.subheader("Add Test Drug")
    with st.form("add_drug_form"):
        drug_name = st.text_input("Drug Name")
        drug_key = st.text_input("Drug Key")
        smiles = st.text_input("SMILES")
        
        submitted = st.form_submit_button("Add Drug")
        if submitted and drug_name and drug_key:
            # Check if drug already exists
            existing_drug = drug_collection.find_one({"_key": drug_key})
            if existing_drug:
                st.error(f"Drug with key {drug_key} already exists")
            else:
                # Insert new drug
                new_drug = {
                    "_key": drug_key,
                    "drug_name": drug_name,
                    "smiles": smiles,
                    "generated": False
                }
                result = drug_collection.insert_one(new_drug)
                st.success(f"Drug added with ID: {result.inserted_id}")
    
    # Search for drugs
    st.subheader("Search Drugs")
    search_term = st.text_input("Search by Drug Name")
    if search_term:
        # Case-insensitive search
        results = list(drug_collection.find(
            {"drug_name": {"$regex": f".*{search_term}.*", "$options": "i"}}
        ).limit(5))
        
        if results:
            st.write(f"Found {len(results)} drugs matching '{search_term}'")
            for result in results:
                # Convert ObjectId to string for display
                if "_id" in result:
                    result["_id"] = str(result["_id"])
                st.json(result)
        else:
            st.write(f"No drugs found matching '{search_term}'")
else:
    st.warning("Please check your MongoDB connection settings")
