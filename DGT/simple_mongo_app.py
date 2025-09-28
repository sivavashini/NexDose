"""
Simple MongoDB-based Drug Discovery Application
This version avoids PyTorch-related issues
"""
import os
import streamlit as st
import json
import base64
from pymongo import MongoClient
from dotenv import load_dotenv

# ================= Database Setup =================

load_dotenv()

# MongoDB configuration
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

# Set up collections if database connection is successful
if db is not None:
    drug_collection = db['drug']
    protein_collection = db['protein']
    drug_protein_collection = db['drug_protein']
    st.sidebar.success(f"Connected to MongoDB: {MONGO_DB}")
else:
    st.sidebar.error("Failed to connect to MongoDB")

# ================= Application UI =================

# Logo and header
def get_base64_image(image_path):
    try:
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode()
    except Exception:
        return None

img_base64 = get_base64_image("logo.png")
if img_base64:
    st.sidebar.markdown(f"<div style='text-align: center;'><img src='data:image/png;base64,{img_base64}' width='175'></div>", unsafe_allow_html=True)
st.sidebar.markdown(f"<h1 style='text-align: center; color: #F3BB4F; font-size: 2rem;'>NexDose</h1>", unsafe_allow_html=True)
st.sidebar.divider()

# Main title
st.title("Drug Discovery Toolkit")
st.markdown("A MongoDB-based tool for drug discovery and analysis")

# ================= Application Features =================

# Tabs for different features
tab1, tab2, tab3 = st.tabs(["Drug Search", "Protein Analysis", "Relationship Explorer"])

with tab1:
    st.header("Drug Search")
    
    # Search form
    search_term = st.text_input("Search for a drug by name")
    
    if search_term and db is not None:
        # Case-insensitive search
        results = list(drug_collection.find(
            {"drug_name": {"$regex": f".*{search_term}.*", "$options": "i"}}
        ).limit(5))
        
        if results:
            st.success(f"Found {len(results)} drugs matching '{search_term}'")
            
            for result in results:
                # Convert ObjectId to string for display
                if "_id" in result:
                    result["_id"] = str(result["_id"])
                
                # Create an expander for each result
                with st.expander(f"{result.get('drug_name', 'Unknown Drug')}"):
                    # Display basic info
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown(f"**Key:** {result.get('_key', 'N/A')}")
                        st.markdown(f"**CAS:** {result.get('cas', 'N/A')}")
                        st.markdown(f"**UNII:** {result.get('unii', 'N/A')}")
                    with col2:
                        st.markdown(f"**ChEMBL:** {result.get('chembl', 'N/A')}")
                        st.markdown(f"**Generated:** {result.get('generated', False)}")
                    
                    # Display SMILES if available
                    if "smiles" in result and result["smiles"]:
                        st.markdown("**SMILES:**")
                        st.code(result["smiles"])
                    
                    # Display related proteins
                    if "_key" in result:
                        drug_key = result["_key"]
                        relationships = list(drug_protein_collection.find({"drug_key": drug_key}))
                        
                        if relationships:
                            st.markdown(f"**Related Proteins ({len(relationships)}):**")
                            for rel in relationships:
                                protein_key = rel.get("protein_key", "")
                                protein = protein_collection.find_one({"_key": protein_key})
                                if protein:
                                    st.markdown(f"- {protein_key}: {protein.get('name', 'Unknown')}")
                        else:
                            st.info("No related proteins found")
        else:
            st.warning(f"No drugs found matching '{search_term}'")
    
    # Add a new drug
    st.subheader("Add New Drug")
    with st.form("add_drug_form"):
        drug_name = st.text_input("Drug Name")
        drug_key = st.text_input("Drug Key")
        smiles = st.text_input("SMILES")
        
        submitted = st.form_submit_button("Add Drug")
        if submitted and drug_name and drug_key and db is not None:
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

with tab2:
    st.header("Protein Analysis")
    
    # Search form
    protein_search = st.text_input("Search for a protein by PDB ID")
    
    if protein_search and db is not None:
        # Case-insensitive search
        protein = protein_collection.find_one({"_key": {"$regex": f"^{protein_search}$", "$options": "i"}})
        
        if protein:
            # Convert ObjectId to string for display
            if "_id" in protein:
                protein["_id"] = str(protein["_id"])
            
            # Display protein info
            st.success(f"Found protein: {protein.get('_key', 'Unknown')}")
            
            # Display basic info
            st.markdown(f"**PDB ID:** {protein.get('_key', 'N/A')}")
            st.markdown(f"**Name:** {protein.get('name', 'N/A')}")
            
            # Display sequence if available
            if "sequence" in protein and protein["sequence"]:
                st.markdown("**Sequence:**")
                st.code(protein["sequence"], language="text")
            
            # Display related drugs
            protein_key = protein.get("_key", "")
            relationships = list(drug_protein_collection.find({"protein_key": protein_key}))
            
            if relationships:
                st.markdown(f"**Related Drugs ({len(relationships)}):**")
                for rel in relationships:
                    drug_key = rel.get("drug_key", "")
                    drug = drug_collection.find_one({"_key": drug_key})
                    if drug:
                        st.markdown(f"- {drug.get('drug_name', 'Unknown')}")
            else:
                st.info("No related drugs found")
        else:
            st.warning(f"No protein found with PDB ID '{protein_search}'")
    
    # Add a new protein
    st.subheader("Add New Protein")
    with st.form("add_protein_form"):
        protein_key = st.text_input("PDB ID")
        protein_name = st.text_input("Protein Name")
        sequence = st.text_area("Amino Acid Sequence")
        
        submitted = st.form_submit_button("Add Protein")
        if submitted and protein_key and db is not None:
            # Check if protein already exists
            existing_protein = protein_collection.find_one({"_key": protein_key})
            if existing_protein:
                st.error(f"Protein with PDB ID {protein_key} already exists")
            else:
                # Insert new protein
                new_protein = {
                    "_key": protein_key,
                    "name": protein_name,
                    "sequence": sequence
                }
                result = protein_collection.insert_one(new_protein)
                st.success(f"Protein added with ID: {result.inserted_id}")

with tab3:
    st.header("Drug-Protein Relationships")
    
    if db is not None:
        # Get statistics
        drug_count = drug_collection.count_documents({})
        protein_count = protein_collection.count_documents({})
        relationship_count = drug_protein_collection.count_documents({})
        
        # Display statistics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Drugs", drug_count)
        with col2:
            st.metric("Proteins", protein_count)
        with col3:
            st.metric("Relationships", relationship_count)
        
        # Add a new relationship
        st.subheader("Add New Relationship")
        with st.form("add_relationship_form"):
            col1, col2 = st.columns(2)
            with col1:
                drug_key = st.text_input("Drug Key")
            with col2:
                protein_key = st.text_input("Protein Key (PDB ID)")
            
            relationship_type = st.selectbox("Relationship Type", ["interacts", "binds", "inhibits", "activates", "other"])
            score = st.slider("Interaction Score", 0.0, 1.0, 0.5)
            
            submitted = st.form_submit_button("Add Relationship")
            if submitted and drug_key and protein_key:
                # Check if drug and protein exist
                drug = drug_collection.find_one({"_key": drug_key})
                protein = protein_collection.find_one({"_key": protein_key})
                
                if not drug:
                    st.error(f"Drug with key {drug_key} not found")
                elif not protein:
                    st.error(f"Protein with PDB ID {protein_key} not found")
                else:
                    # Check if relationship already exists
                    existing = drug_protein_collection.find_one({
                        "drug_key": drug_key,
                        "protein_key": protein_key
                    })
                    
                    if existing:
                        st.error(f"Relationship between {drug_key} and {protein_key} already exists")
                    else:
                        # Create relationship
                        relationship = {
                            "drug_id": str(drug["_id"]),
                            "protein_id": str(protein["_id"]),
                            "drug_key": drug_key,
                            "protein_key": protein_key,
                            "type": relationship_type,
                            "score": score,
                            "generated": False
                        }
                        result = drug_protein_collection.insert_one(relationship)
                        st.success(f"Relationship added with ID: {result.inserted_id}")
        
        # View existing relationships
        st.subheader("Recent Relationships")
        relationships = list(drug_protein_collection.find().sort("_id", -1).limit(10))
        
        for rel in relationships:
            # Get drug and protein info
            drug = drug_collection.find_one({"_key": rel.get("drug_key", "")})
            protein = protein_collection.find_one({"_key": rel.get("protein_key", "")})
            
            drug_name = drug.get("drug_name", "Unknown Drug") if drug else "Unknown Drug"
            protein_name = protein.get("name", rel.get("protein_key", "Unknown")) if protein else rel.get("protein_key", "Unknown")
            
            # Display relationship
            with st.expander(f"{drug_name} → {protein_name}"):
                st.markdown(f"**Type:** {rel.get('type', 'interacts')}")
                st.markdown(f"**Score:** {rel.get('score', 0.0)}")
                st.markdown(f"**Generated:** {rel.get('generated', False)}")
                
                # Add option to delete relationship
                if st.button(f"Delete Relationship", key=f"del_{str(rel['_id'])}"):
                    drug_protein_collection.delete_one({"_id": rel["_id"]})
                    st.success("Relationship deleted")
                    st.rerun()

# ================= Footer =================
st.divider()
st.markdown("**Drug Discovery Toolkit** - MongoDB Version")
st.markdown("This application uses MongoDB for storing and querying drug, protein, and relationship data.")
