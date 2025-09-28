import streamlit as st
import os
import pandas as pd
import numpy as np
from pymongo import MongoClient
from dotenv import load_dotenv
import google.generativeai as genai
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.schema import HumanMessage, SystemMessage
import json
from rdkit import Chem
from rdkit.Chem import Draw, AllChem
import io
import base64
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity

# Load environment variables
load_dotenv()
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB = os.getenv("MONGO_DB", "drug_discovery")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Configure Google Gemini API
if GOOGLE_API_KEY:
    genai.configure(api_key=GOOGLE_API_KEY)
    llm = ChatGoogleGenerativeAI(model="gemini-pro")
else:
    st.warning("Google API Key not found. Using mock LLM.")
    # Mock LLM for testing
    class MockLLM:
        def invoke(self, messages):
            return "This is a mock response. Please set up a valid Google API Key."
    llm = MockLLM()

# MongoDB Connection
def get_database():
    try:
        client = MongoClient(MONGO_URI)
        db = client[MONGO_DB]
        return db
    except Exception as e:
        st.error(f"Error connecting to MongoDB: {e}")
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

# ChemBERTa Embeddings (simplified version)
def get_molecule_embedding(smiles, embedding_dim=768):
    """
    Generate a mock embedding for a molecule using RDKit fingerprints.
    In a real implementation, this would use ChemBERTa.
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return np.random.rand(embedding_dim)
        
        # Use Morgan fingerprint as a simplified embedding
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=embedding_dim)
        return np.array(fp)
    except:
        return np.random.rand(embedding_dim)

# ADMET Profiling (simplified)
def predict_admet(smiles):
    """
    Predict ADMET properties for a molecule.
    This is a simplified mock implementation.
    """
    properties = {
        "Absorption": np.random.uniform(0, 1),
        "Distribution": np.random.uniform(0, 1),
        "Metabolism": np.random.uniform(0, 1),
        "Excretion": np.random.uniform(0, 1),
        "Toxicity": np.random.uniform(0, 1),
        "Solubility": np.random.uniform(0, 1),
        "Drug-likeness": np.random.uniform(0, 1)
    }
    return properties

# Binding Affinity Prediction (simplified)
def predict_binding_affinity(smiles, protein_sequence):
    """
    Predict binding affinity between a drug and protein.
    This is a simplified mock implementation.
    """
    return np.random.uniform(0, 10)  # Higher is better

# Generate Molecules (simplified)
def generate_molecules(scaffold=None, num_molecules=5):
    """
    Generate new molecules based on a scaffold.
    This is a simplified mock implementation.
    """
    # In a real implementation, this would use a transformer model
    sample_smiles = [
        "CC(=O)OC1=CC=CC=C1C(=O)O",  # Aspirin
        "CC1=C(C=C(C=C1)S(=O)(=O)N)CC2=CC=C(C=C2)S(=O)(=O)N",  # Glipizide
        "CC(C)NCC(COC1=CC=C(C=C1)CCOC)O",  # Metoprolol
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",  # Caffeine
        "CN1C2=C(C(=O)N(C1=O)C)NC=N2",  # Theophylline
    ]
    
    return sample_smiles[:num_molecules]

# Molecule Visualization
def smiles_to_image(smiles, size=(300, 200)):
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        
        img = Draw.MolToImage(mol, size=size)
        return img
    except:
        return None

def get_image_base64(img):
    buffered = io.BytesIO()
    img.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return img_str

# Streamlit App
st.title("NexDose Drug Discovery Toolkit")
st.markdown("""
This application provides a comprehensive toolkit for drug discovery, including:
- Molecule generation and optimization
- Drug-protein interaction prediction
- ADMET profiling
- Molecular similarity search
- Knowledge base exploration
""")

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.selectbox(
    "Choose a page", 
    ["Drug Search", "Molecule Generation", "Protein Analysis", "Binding Prediction", "Knowledge Explorer"]
)

# Drug Search Page
if page == "Drug Search":
    st.header("Drug Search and Analysis")
    
    # Search form
    search_term = st.text_input("Search for a drug by name")
    
    if search_term and db is not None:
        # Case-insensitive search
        results = list(drug_collection.find(
            {"drug_name": {"$regex": f".*{search_term}.*", "$options": "i"}}
        ).limit(5))
        
        if results:
            st.success(f"Found {len(results)} results")
            
            for result in results:
                with st.expander(f"{result.get('drug_name', 'Unknown')}"):
                    col1, col2 = st.columns([1, 2])
                    
                    with col1:
                        smiles = result.get('smiles', '')
                        if smiles:
                            img = smiles_to_image(smiles)
                            if img:
                                st.image(img, caption="Molecular Structure")
                    
                    with col2:
                        # Display drug details
                        st.write(f"**Drug Name:** {result.get('drug_name', 'Unknown')}")
                        st.write(f"**Key:** {result.get('_key', 'Unknown')}")
                        st.write(f"**SMILES:** {smiles}")
                        
                        # ADMET properties
                        if smiles:
                            st.subheader("ADMET Properties")
                            admet = predict_admet(smiles)
                            
                            # Create a DataFrame for better display
                            admet_df = pd.DataFrame({
                                'Property': list(admet.keys()),
                                'Value': list(admet.values())
                            })
                            st.table(admet_df)
                            
                            # Find similar drugs
                            st.subheader("Similar Drugs")
                            embedding = get_molecule_embedding(smiles)
                            
                            # Find drugs with embeddings
                            all_drugs = list(drug_collection.find(
                                {"embedding": {"$exists": True}},
                                {"_key": 1, "drug_name": 1, "embedding": 1}
                            ).limit(100))
                            
                            # Calculate similarity
                            similarities = []
                            for drug in all_drugs:
                                if drug.get('_id') != result.get('_id') and 'embedding' in drug:
                                    drug_embedding = drug.get('embedding')
                                    if drug_embedding:
                                        # Calculate cosine similarity
                                        sim = cosine_similarity([embedding], [drug_embedding])[0][0]
                                        similarities.append({
                                            'drug_name': drug.get('drug_name', 'Unknown'),
                                            'similarity': sim
                                        })
                            
                            # Sort by similarity
                            similarities.sort(key=lambda x: x['similarity'], reverse=True)
                            
                            # Display top 5
                            if similarities:
                                sim_df = pd.DataFrame(similarities[:5])
                                st.table(sim_df)
                            else:
                                st.info("No similar drugs found")
        else:
            st.warning(f"No drugs found matching '{search_term}'")
    
    # Add new drug form
    st.header("Add New Drug")
    with st.form("add_drug_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            drug_name = st.text_input("Drug Name")
            drug_key = st.text_input("Drug Key (unique identifier)")
        
        with col2:
            smiles = st.text_input("SMILES")
        
        submitted = st.form_submit_button("Add Drug")
        if submitted and drug_name and drug_key and db is not None:
            # Check if drug already exists
            existing_drug = drug_collection.find_one({"_key": drug_key})
            if existing_drug:
                st.error(f"Drug with key '{drug_key}' already exists")
            else:
                # Generate embedding
                embedding = get_molecule_embedding(smiles).tolist() if smiles else None
                
                # Create document
                drug_doc = {
                    "_key": drug_key,
                    "drug_name": drug_name,
                    "smiles": smiles,
                    "embedding": embedding,
                    "generated": False
                }
                
                # Insert into database
                drug_collection.insert_one(drug_doc)
                st.success(f"Added drug: {drug_name}")

# Molecule Generation Page
elif page == "Molecule Generation":
    st.header("De Novo Molecule Generation")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        generation_method = st.selectbox(
            "Generation Method",
            ["From Scratch", "Based on Scaffold", "Based on Target"]
        )
        
        num_molecules = st.slider("Number of Molecules", 1, 10, 5)
        
        scaffold = None
        if generation_method == "Based on Scaffold":
            scaffold = st.text_input("Enter SMILES for scaffold")
        
        target_protein = None
        if generation_method == "Based on Target":
            target_protein = st.text_input("Enter target protein PDB ID")
            
        if st.button("Generate Molecules"):
            with st.spinner("Generating molecules..."):
                generated_smiles = generate_molecules(scaffold, num_molecules)
                
                st.session_state.generated_molecules = generated_smiles
                st.success(f"Generated {len(generated_smiles)} molecules")
    
    with col2:
        if 'generated_molecules' in st.session_state:
            for i, smiles in enumerate(st.session_state.generated_molecules):
                with st.expander(f"Molecule {i+1}"):
                    img = smiles_to_image(smiles)
                    if img:
                        st.image(img)
                    
                    st.write(f"**SMILES:** {smiles}")
                    
                    # ADMET properties
                    admet = predict_admet(smiles)
                    st.write("**ADMET Properties:**")
                    for prop, value in admet.items():
                        st.write(f"- {prop}: {value:.2f}")
                    
                    # Save to database
                    if st.button(f"Save Molecule {i+1} to Database", key=f"save_{i}"):
                        if db is not None:
                            # Generate a unique key
                            import hashlib
                            key = hashlib.md5(smiles.encode()).hexdigest()[:10]
                            
                            # Check if already exists
                            existing = drug_collection.find_one({"smiles": smiles})
                            if existing:
                                st.error("This molecule already exists in the database")
                            else:
                                # Create document
                                drug_doc = {
                                    "_key": f"GEN_{key}",
                                    "drug_name": f"Generated Compound {key}",
                                    "smiles": smiles,
                                    "embedding": get_molecule_embedding(smiles).tolist(),
                                    "generated": True,
                                    "admet": admet
                                }
                                
                                # Insert into database
                                drug_collection.insert_one(drug_doc)
                                st.success(f"Saved molecule to database with key: GEN_{key}")

# Protein Analysis Page
elif page == "Protein Analysis":
    st.header("Protein Analysis")
    
    # Search form
    protein_search = st.text_input("Search for a protein by PDB ID")
    
    if protein_search and db is not None:
        # Case-insensitive search
        protein = protein_collection.find_one({"_key": {"$regex": f"^{protein_search}$", "$options": "i"}})
        
        if protein:
            st.success(f"Found protein: {protein.get('_key', 'Unknown')}")
            
            # Display protein details
            st.subheader("Protein Details")
            st.write(f"**PDB ID:** {protein.get('_key', 'Unknown')}")
            st.write(f"**Name:** {protein.get('name', 'Unknown')}")
            
            # Display sequence if available
            sequence = protein.get('sequence', '')
            if sequence:
                with st.expander("Amino Acid Sequence"):
                    st.text(sequence)
            
            # Find related drugs
            st.subheader("Related Drugs")
            
            # Get protein ID
            protein_id = str(protein.get('_id', ''))
            
            # Find relationships
            if protein_id:
                relationships = list(drug_protein_collection.find({"protein_id": protein_id}))
                
                if relationships:
                    st.write(f"Found {len(relationships)} related drugs")
                    
                    for rel in relationships:
                        drug_key = rel.get('drug_key', '')
                        if drug_key:
                            drug = drug_collection.find_one({"_key": drug_key})
                            if drug:
                                with st.expander(f"{drug.get('drug_name', 'Unknown')}"):
                                    col1, col2 = st.columns([1, 2])
                                    
                                    with col1:
                                        smiles = drug.get('smiles', '')
                                        if smiles:
                                            img = smiles_to_image(smiles)
                                            if img:
                                                st.image(img)
                                    
                                    with col2:
                                        st.write(f"**Drug Name:** {drug.get('drug_name', 'Unknown')}")
                                        st.write(f"**Relationship Type:** {rel.get('type', 'Unknown')}")
                                        st.write(f"**Interaction Score:** {rel.get('score', 0.0)}")
                else:
                    st.info("No related drugs found")
        else:
            st.warning(f"No protein found with PDB ID '{protein_search}'")
    
    # Add new protein form
    st.header("Add New Protein")
    with st.form("add_protein_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            protein_key = st.text_input("PDB ID")
            protein_name = st.text_input("Protein Name")
        
        with col2:
            sequence = st.text_area("Amino Acid Sequence")
        
        submitted = st.form_submit_button("Add Protein")
        if submitted and protein_key and db is not None:
            # Check if protein already exists
            existing_protein = protein_collection.find_one({"_key": protein_key})
            if existing_protein:
                st.error(f"Protein with PDB ID '{protein_key}' already exists")
            else:
                # Create document
                protein_doc = {
                    "_key": protein_key,
                    "name": protein_name,
                    "sequence": sequence
                }
                
                # Insert into database
                protein_collection.insert_one(protein_doc)
                st.success(f"Added protein: {protein_key}")

# Binding Prediction Page
elif page == "Binding Prediction":
    st.header("Drug-Protein Binding Prediction")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Drug selection
        drug_option = st.radio("Select Drug Option", ["From Database", "Custom SMILES"])
        
        if drug_option == "From Database":
            # Get all drugs
            if db is not None:
                drugs = list(drug_collection.find({}, {"_key": 1, "drug_name": 1}).limit(100))
                drug_options = [f"{d.get('drug_name', 'Unknown')} ({d.get('_key', '')})" for d in drugs]
                
                selected_drug = st.selectbox("Select Drug", drug_options)
                if selected_drug:
                    drug_key = selected_drug.split("(")[-1].strip(")")
                    drug = drug_collection.find_one({"_key": drug_key})
                    if drug:
                        smiles = drug.get('smiles', '')
                        
                        if smiles:
                            img = smiles_to_image(smiles)
                            if img:
                                st.image(img, caption="Drug Structure")
        else:
            smiles = st.text_input("Enter SMILES")
            if smiles:
                img = smiles_to_image(smiles)
                if img:
                    st.image(img, caption="Drug Structure")
    
    with col2:
        # Protein selection
        protein_option = st.radio("Select Protein Option", ["From Database", "Custom Sequence"])
        
        if protein_option == "From Database":
            # Get all proteins
            if db is not None:
                proteins = list(protein_collection.find({}, {"_key": 1, "name": 1}).limit(100))
                protein_options = [f"{p.get('name', 'Unknown')} ({p.get('_key', '')})" for p in proteins]
                
                selected_protein = st.selectbox("Select Protein", protein_options)
                if selected_protein:
                    protein_key = selected_protein.split("(")[-1].strip(")")
                    protein = protein_collection.find_one({"_key": protein_key})
                    if protein:
                        sequence = protein.get('sequence', '')
        else:
            sequence = st.text_area("Enter Protein Sequence")
    
    if st.button("Predict Binding Affinity"):
        if 'smiles' in locals() and smiles and 'sequence' in locals() and sequence:
            with st.spinner("Predicting binding affinity..."):
                # Predict binding affinity
                affinity = predict_binding_affinity(smiles, sequence)
                
                st.success(f"Predicted Binding Affinity: {affinity:.2f}")
                
                # Interpretation
                if affinity > 7:
                    st.write("Interpretation: **Strong binding**")
                elif affinity > 5:
                    st.write("Interpretation: **Moderate binding**")
                else:
                    st.write("Interpretation: **Weak binding**")
                
                # Save relationship to database
                if db is not None and drug_option == "From Database" and protein_option == "From Database":
                    if st.button("Save Relationship to Database"):
                        # Get drug and protein IDs
                        drug_id = str(drug.get('_id', ''))
                        protein_id = str(protein.get('_id', ''))
                        
                        if drug_id and protein_id:
                            # Check if relationship already exists
                            existing = drug_protein_collection.find_one({
                                "drug_id": drug_id,
                                "protein_id": protein_id
                            })
                            
                            if existing:
                                st.error("This relationship already exists in the database")
                            else:
                                # Create relationship document
                                rel_doc = {
                                    "drug_id": drug_id,
                                    "protein_id": protein_id,
                                    "drug_key": drug_key,
                                    "protein_key": protein_key,
                                    "type": "predicted_binding",
                                    "score": float(affinity)
                                }
                                
                                # Insert into database
                                drug_protein_collection.insert_one(rel_doc)
                                st.success("Saved relationship to database")
        else:
            st.error("Please provide both drug SMILES and protein sequence")

# Knowledge Explorer Page
elif page == "Knowledge Explorer":
    st.header("Biomedical Knowledge Explorer")
    
    # Natural language query
    query = st.text_input("Ask a question about drugs, proteins, or interactions")
    
    if query and GOOGLE_API_KEY:
        with st.spinner("Processing your query..."):
            # Use Gemini to process the query
            system_message = """
            You are a biomedical knowledge assistant. You have access to a database of drugs, proteins, and their interactions.
            Answer the user's question based on your knowledge of drug discovery, medicinal chemistry, and biology.
            If you don't know the answer, say so.
            """
            
            messages = [
                SystemMessage(content=system_message),
                HumanMessage(content=query)
            ]
            
            try:
                response = llm.invoke(messages)
                st.write(response)
            except Exception as e:
                st.error(f"Error processing query: {e}")
    elif query:
        st.warning("Google API Key not configured. Please set up a valid API key to use this feature.")
    
    # Database statistics
    if db is not None:
        st.subheader("Database Statistics")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            drug_count = drug_collection.count_documents({})
            st.metric("Drugs", drug_count)
        
        with col2:
            protein_count = protein_collection.count_documents({})
            st.metric("Proteins", protein_count)
        
        with col3:
            relationship_count = drug_protein_collection.count_documents({})
            st.metric("Relationships", relationship_count)
        
        # Recent additions
        st.subheader("Recent Additions")
        
        recent_drugs = list(drug_collection.find().sort("_id", -1).limit(5))
        if recent_drugs:
            st.write("**Recent Drugs:**")
            for drug in recent_drugs:
                st.write(f"- {drug.get('drug_name', 'Unknown')} ({drug.get('_key', '')})")
        
        recent_proteins = list(protein_collection.find().sort("_id", -1).limit(5))
        if recent_proteins:
            st.write("**Recent Proteins:**")
            for protein in recent_proteins:
                st.write(f"- {protein.get('name', 'Unknown')} ({protein.get('_key', '')})")
