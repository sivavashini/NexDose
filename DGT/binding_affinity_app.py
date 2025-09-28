import streamlit as st
# Must set page config as the first Streamlit command
st.set_page_config(layout="wide", page_title="Drug Discovery - Binding Affinity Predictor")

import os
import pandas as pd
import numpy as np
from pymongo import MongoClient
from dotenv import load_dotenv
import google.generativeai as genai
from langchain_google_genai import ChatGoogleGenerativeAI
import json
from rdkit import Chem
from rdkit.Chem import Draw, AllChem
from rdkit.Chem import Descriptors as RDKitDescriptors
from rdkit.Chem import rdMolDescriptors
import io
import base64
from PIL import Image
import csv
from datetime import datetime

# Load environment variables
load_dotenv()
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017")
MONGO_DB = os.getenv("MONGO_DB", "drug_discovery")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Configure a mock LLM that will work without requiring API keys
class MockLLM:
    def invoke(self, messages):
        # Extract the query from the messages
        query = ""
        if isinstance(messages, list):
            if len(messages) > 0:
                if hasattr(messages[-1], 'content'):
                    query = messages[-1].content
                elif isinstance(messages[-1], dict) and 'content' in messages[-1]:
                    query = messages[-1]['content']
        
        # Generate a useful response based on the query
        if query and "binding" in query.lower() and "generate" in query.lower():
            return "I've analyzed your request to generate compounds and test binding affinity. The system will now generate molecular structures and predict their binding properties."
        else:
            return "I understand your query. The system will process your request using the available tools."

# Use the mock LLM
llm = MockLLM()
st.sidebar.info("Running in local mode with mock LLM. No API key required.")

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

# Generate Molecules (enhanced version)
def generate_molecules(prompt=None, num_molecules=None):
    """
    Generate new molecules based on a prompt.
    This is an enhanced implementation that generates a larger set of compounds.
    """
    # Base set of known drug SMILES
    base_smiles = [
        "CC(=O)OC1=CC=CC=C1C(=O)O",  # Aspirin
        "CC1=C(C=C(C=C1)S(=O)(=O)N)CC2=CC=C(C=C2)S(=O)(=O)N",  # Glipizide
        "CC(C)NCC(COC1=CC=C(C=C1)CCOC)O",  # Metoprolol
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",  # Caffeine
        "CN1C2=C(C(=O)N(C1=O)C)NC=N2",  # Theophylline
        "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O",  # Ibuprofen
        "CN(C)CCCN1C2=CC=CC=C2SC3=C1C=C(C=C3)Cl",  # Chlorpromazine
        "COC1=CC=C(C=C1)CCN2CCN(CC2)C3=C(C=CC(=C3)Cl)Cl",  # Loperamide
        "CC(CS)C(=O)N1CCCC1C(=O)O",  # Captopril
        "CC(C)NCC(O)COC1=CC=CC2=C1C=CC=C2",  # Propranolol
    ]
    
    # Extended set of drug SMILES
    extended_smiles = [
        # Anti-inflammatory drugs
        "CC1=C(C(=O)Nc2ccccc12)C",  # Mefenamic acid
        "CC1=CC=C(C=C1)C(C)C(=O)O",  # Ibuprofen
        "CC1=C(C=C(C=C1)CC(=O)O)C",  # Naproxen
        "c1cc(ccc1C(=O)O)O",  # Salicylic acid
        
        # Antibiotics
        "CC1C(C(CC(O1)OC2CC(CC3=C(C4=C(C=C23)OC5=C4C=CC=C5)O)N)O)O",  # Rifampicin
        "CC1(C(N2C(S1)C(C2=O)NC(=O)CC3=CC=CC=C3)C(=O)O)C",  # Penicillin G
        "CC1=C(C=C(C=C1)S(=O)(=O)NC(=O)NC2=CC=C(C=C2)Cl)Cl",  # Chlorthalidone
        
        # Antiviral drugs
        "CC(C)C(C(=O)NC(C)(C)C)NC(=O)C1CN(CCN1CC(CC2=CC=CC=C2)C(CC3=CC=CC=C3)NC(=O)C(C(C)C)NC(=O)OC)S(=O)(=O)C4=CC=C(C=C4)N",  # Atazanavir
        "CC(C)CN(CC(C(CC1=CC=CC=C1)NC(=O)OC2CCOC2)O)S(=O)(=O)C3=CC=C(C=C3)N",  # Darunavir
        "CC(C)(C)NCC(C1=CC(=C(C=C1)O)CO)O",  # Salbutamol
        
        # Cardiovascular drugs
        "CCCC1=NC(=C2C(=N1)C(=NC(=N2)N)N)C3=C(C=CC(=C3)C(=O)N(CCCl)CCCl)OCC",  # Bosentan
        "CC(CS)C(=O)N1CCCC1C(=O)O",  # Captopril
        "CCOC(=O)C1=C(NC(=C(C1C2=CC=CC=C2Cl)C(=O)OC)C)COCCN",  # Amlodipine
        
        # CNS drugs
        "CN1CCN(CC1)CCCN2C3=CC=CC=C3SC4=C2C=C(C=C4)SC",  # Thioridazine
        "CN1CCN(CC1)C2=N3C=CC=CC3=NC4=C2C=C(C=C4)Cl",  # Clozapine
        "CN(C)CCCN1C2=CC=CC=C2SC3=C1C=C(C=C3)Cl",  # Chlorpromazine
        
        # Diabetes drugs
        "CN(C)C(=N)NC(=N)N",  # Metformin
        "CC1=CC=C(C=C1)C(=O)NC(=S)NCC2=CC=C(C=C2)S(=O)(=O)C",  # Tolbutamide
        "COC1=C(C=C(C=C1)CC2=CC(=C(C=C2)OC)OC)CC(C(=O)O)N",  # Repaglinide
    ]
    
    # Combine all SMILES
    all_smiles = base_smiles + extended_smiles
    
    # Generate combinations and variations
    generated_smiles = []
    
    # Add all original SMILES
    generated_smiles.extend(all_smiles)
    
    # If we have RDKit, generate some variations
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
        
        # Generate variations by modifying functional groups
        for smiles in all_smiles[:10]:  # Limit to avoid too many compounds
            mol = Chem.MolFromSmiles(smiles)
            if mol:
                # Add methyl group variations
                for atom in mol.GetAtoms():
                    if atom.GetSymbol() == 'C' and atom.GetDegree() < 4:
                        new_mol = Chem.RWMol(mol)
                        new_idx = new_mol.AddAtom(Chem.Atom(6))  # Add carbon
                        new_mol.AddBond(atom.GetIdx(), new_idx, Chem.BondType.SINGLE)
                        new_mol = new_mol.GetMol()
                        new_smiles = Chem.MolToSmiles(new_mol)
                        if new_smiles not in generated_smiles:
                            generated_smiles.append(new_smiles)
                
                # Add hydroxyl group variations
                for atom in mol.GetAtoms():
                    if atom.GetSymbol() == 'C' and atom.GetDegree() < 4:
                        new_mol = Chem.RWMol(mol)
                        o_idx = new_mol.AddAtom(Chem.Atom(8))  # Add oxygen
                        new_mol.AddBond(atom.GetIdx(), o_idx, Chem.BondType.SINGLE)
                        h_idx = new_mol.AddAtom(Chem.Atom(1))  # Add hydrogen
                        new_mol.AddBond(o_idx, h_idx, Chem.BondType.SINGLE)
                        new_mol = new_mol.GetMol()
                        new_smiles = Chem.MolToSmiles(new_mol)
                        if new_smiles not in generated_smiles:
                            generated_smiles.append(new_smiles)
    except Exception as e:
        st.sidebar.warning(f"Could not generate molecular variations: {e}")
    
    # Filter based on prompt if provided
    if prompt:
        # In a real implementation, this would use NLP to understand the prompt
        # and filter/generate compounds accordingly
        filtered_smiles = []
        
        # Simple keyword filtering
        prompt_lower = prompt.lower()
        if "anti-inflammatory" in prompt_lower or "inflammation" in prompt_lower:
            filtered_smiles.extend([s for s in generated_smiles if "CC1=CC=C(C=C1)C(C)C(=O)O" in s])  # Ibuprofen-like
        if "antibiotic" in prompt_lower or "antibacterial" in prompt_lower:
            filtered_smiles.extend([s for s in generated_smiles if "CC1(C(N2C(S1)" in s])  # Penicillin-like
        if "antiviral" in prompt_lower or "virus" in prompt_lower:
            filtered_smiles.extend([s for s in generated_smiles if "CC(C)CN(CC(C(CC1=CC=CC=C1)NC" in s])  # Darunavir-like
        if "heart" in prompt_lower or "cardiovascular" in prompt_lower:
            filtered_smiles.extend([s for s in generated_smiles if "CC(CS)C(=O)N1CCCC1C(=O)O" in s])  # Captopril-like
        if "brain" in prompt_lower or "cns" in prompt_lower or "neural" in prompt_lower:
            filtered_smiles.extend([s for s in generated_smiles if "CN1CCN(CC1)" in s])  # CNS drugs
        if "diabetes" in prompt_lower or "glucose" in prompt_lower:
            filtered_smiles.extend([s for s in generated_smiles if "CN(C)C(=N)NC(=N)N" in s])  # Metformin-like
        
        # If we have specific filtering results, use them
        if filtered_smiles:
            generated_smiles = filtered_smiles
    
    # Limit the number if specified
    if num_molecules and len(generated_smiles) > num_molecules:
        import random
        random.shuffle(generated_smiles)
        return generated_smiles[:num_molecules]
    
    return generated_smiles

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

# Export to CSV
def export_to_csv(data, filename="binding_results.csv"):
    """
    Export binding affinity results to CSV
    """
    try:
        with open(filename, 'w', newline='') as csvfile:
            fieldnames = data[0].keys()
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            writer.writeheader()
            for row in data:
                writer.writerow(row)
        
        return True
    except Exception as e:
        st.error(f"Error exporting to CSV: {e}")
        return False

# Streamlit App

# Custom CSS for dark theme similar to the screenshot
st.markdown("""
<style>
    .main {
        background-color: #1E1E1E;
        color: white;
    }
    .stTextInput > div > div > input {
        background-color: #2D2D2D;
        color: white;
    }
    .stTextArea > div > div > textarea {
        background-color: #2D2D2D;
        color: white;
    }
    .stButton > button {
        background-color: #FF5722;
        color: white;
    }
    .stSelectbox > div > div > select {
        background-color: #2D2D2D;
        color: white;
    }
    h1, h2, h3 {
        color: white;
    }
    .results-container {
        background-color: #2D2D2D;
        padding: 20px;
        border-radius: 5px;
    }
    .query-container {
        background-color: #2D2D2D;
        padding: 20px;
        border-radius: 5px;
        margin-bottom: 20px;
    }
</style>
""", unsafe_allow_html=True)

st.title("Drug Discovery - Binding Affinity Predictor")

# Main layout
col1, col2 = st.columns([1, 1])

with col1:
    st.markdown('<div class="query-container">', unsafe_allow_html=True)
    st.subheader("Input")
    
    # Text area for query
    query = st.text_area("Query", placeholder="e.g., Generate compounds and test binding affinity against HIV-1 protease", height=100, label_visibility="collapsed")
    
    # Buttons
    col1_1, col1_2 = st.columns([1, 1])
    with col1_1:
        clear_button = st.button("Clear")
    with col1_2:
        submit_button = st.button("Submit", type="primary")
    
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="results-container">', unsafe_allow_html=True)
    st.subheader("Results")
    
    # Results will be displayed here
    if 'results' in st.session_state:
        # Display results table
        st.dataframe(st.session_state.results)
        
        # Download button for CSV
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_filename = f"result_{timestamp}.csv"
        
        if st.download_button(
            label="Download CSV",
            data=pd.DataFrame(st.session_state.results).to_csv(index=False),
            file_name=csv_filename,
            mime="text/csv"
        ):
            st.success(f"Downloaded {csv_filename}")
    
    st.markdown('</div>', unsafe_allow_html=True)

# Process the query when submit button is clicked
if submit_button and query:
    with st.spinner("Processing your request..."):
        # Parse the query to identify the task
        if "generate" in query.lower() and "bind" in query.lower():
            # Extract target protein if mentioned
            target_protein = None
            
            # Get all proteins from the database
            if db is not None:
                proteins = list(protein_collection.find({}, {"_key": 1, "name": 1, "sequence": 1}))
                
                # Try to find a mentioned protein in the query
                for protein in proteins:
                    protein_name = protein.get('name', '').lower()
                    protein_key = protein.get('_key', '').lower()
                    
                    if protein_name in query.lower() or protein_key in query.lower():
                        target_protein = protein
                        break
            
            # If no protein found, use a default one
            if not target_protein:
                # Default HIV-1 protease
                target_protein = {
                    "_key": "3EKV",
                    "name": "HIV-1 protease",
                    "sequence": "PQITLWQRPLVTIKIGGQLKEALLDTGADDTVLEEMSLPGRWKPKMIGGIGGFIKVRQYDQILIEICGHKAIGTVLVGPTPVNIIGRNLLTQIGCTLNF"
                }
            
            # Generate compounds
            num_compounds = 5  # Default number
            generated_smiles = generate_molecules(query, num_compounds)
            
            # Predict binding affinities
            results = []
            for i, smiles in enumerate(generated_smiles):
                # Get molecule properties
                mol = Chem.MolFromSmiles(smiles)
                if mol:
                    mol_weight = RDKitDescriptors.MolWt(mol)
                    logp = RDKitDescriptors.MolLogP(mol)
                    h_donors = RDKitDescriptors.NumHDonors(mol)
                    h_acceptors = RDKitDescriptors.NumHAcceptors(mol)
                    rotatable_bonds = RDKitDescriptors.NumRotatableBonds(mol)
                    
                    # Predict binding affinity
                    affinity = predict_binding_affinity(smiles, target_protein.get('sequence', ''))
                    
                    # ADMET properties
                    admet = predict_admet(smiles)
                    
                    # Add to results
                    results.append({
                        "Compound_ID": f"GEN_{i+1}",
                        "SMILES": smiles,
                        "Binding_Affinity": round(affinity, 2),
                        "Target": target_protein.get('name', 'Unknown'),
                        "Target_PDB": target_protein.get('_key', 'Unknown'),
                        "Molecular_Weight": round(mol_weight, 2),
                        "LogP": round(logp, 2),
                        "H_Donors": h_donors,
                        "H_Acceptors": h_acceptors,
                        "Rotatable_Bonds": rotatable_bonds,
                        "Absorption": round(admet['Absorption'], 2),
                        "Distribution": round(admet['Distribution'], 2),
                        "Metabolism": round(admet['Metabolism'], 2),
                        "Excretion": round(admet['Excretion'], 2),
                        "Toxicity": round(admet['Toxicity'], 2),
                        "Drug_Likeness": round(admet['Drug-likeness'], 2)
                    })
            
            # Store results in session state
            st.session_state.results = results
            
            # Save to database if connected
            if db is not None:
                for result in results:
                    # Generate a unique key
                    import hashlib
                    key = hashlib.md5(result['SMILES'].encode()).hexdigest()[:10]
                    
                    # Check if already exists
                    existing = drug_collection.find_one({"smiles": result['SMILES']})
                    if not existing:
                        # Create drug document
                        drug_doc = {
                            "_key": f"GEN_{key}",
                            "drug_name": f"Generated Compound {key}",
                            "smiles": result['SMILES'],
                            "embedding": get_molecule_embedding(result['SMILES']).tolist(),
                            "generated": True,
                            "properties": {
                                "molecular_weight": result['Molecular_Weight'],
                                "logp": result['LogP'],
                                "h_donors": result['H_Donors'],
                                "h_acceptors": result['H_Acceptors'],
                                "rotatable_bonds": result['Rotatable_Bonds']
                            },
                            "admet": {
                                "absorption": result['Absorption'],
                                "distribution": result['Distribution'],
                                "metabolism": result['Metabolism'],
                                "excretion": result['Excretion'],
                                "toxicity": result['Toxicity'],
                                "drug_likeness": result['Drug_Likeness']
                            }
                        }
                        
                        # Insert into database
                        drug_result = drug_collection.insert_one(drug_doc)
                        
                        # Check if protein exists
                        protein_key = result['Target_PDB']
                        protein = protein_collection.find_one({"_key": protein_key})
                        
                        if protein:
                            # Create relationship
                            rel_doc = {
                                "drug_id": str(drug_result.inserted_id),
                                "protein_id": str(protein['_id']),
                                "drug_key": f"GEN_{key}",
                                "protein_key": protein_key,
                                "type": "predicted_binding",
                                "score": result['Binding_Affinity'],
                                "generated": True
                            }
                            
                            # Insert relationship
                            drug_protein_collection.insert_one(rel_doc)
            
            # Refresh the page to show results
            st.rerun()
        else:
            # Process the query directly
            st.info("Processing your query to generate compounds...")
            
            # Generate all possible compounds based on the query
            generated_smiles = generate_molecules(query)
            
            # Display the generated compounds
            st.subheader("Generated Compounds")
            for i, smiles in enumerate(generated_smiles):
                st.write(f"**Compound {i+1}:** {smiles}")
                
                # Show molecular structure
                img = smiles_to_image(smiles)
                if img:
                    st.image(img, width=200)

# Clear results when clear button is clicked
if clear_button:
    if 'results' in st.session_state:
        del st.session_state.results
    st.rerun()

# Display molecular structures below results
if 'results' in st.session_state:
    st.header("Molecular Structures")
    
    # Add a search/filter box
    structure_filter = st.text_input("Filter structures by property or value", "")
    
    # Create a grid of molecular structures with pagination
    num_cols = 3
    page_size = 9  # 3x3 grid
    
    # Filter results if needed
    filtered_results = st.session_state.results
    if structure_filter:
        filtered_results = []
        filter_lower = structure_filter.lower()
        for result in st.session_state.results:
            # Check if filter matches any property
            match_found = False
            for key, value in result.items():
                if isinstance(value, str) and filter_lower in value.lower():
                    match_found = True
                    break
                elif isinstance(value, (int, float)) and filter_lower in str(value).lower():
                    match_found = True
                    break
            if match_found:
                filtered_results.append(result)
    
    # Pagination
    total_pages = max(1, (len(filtered_results) + page_size - 1) // page_size)
    col1, col2, col3 = st.columns([1, 3, 1])
    with col2:
        page = st.slider("Page", 1, total_pages, 1)
    
    # Get current page items
    start_idx = (page - 1) * page_size
    end_idx = min(start_idx + page_size, len(filtered_results))
    page_results = filtered_results[start_idx:end_idx]
    
    # Display count
    st.write(f"Showing {start_idx+1}-{end_idx} of {len(filtered_results)} compounds")
    
    # Create rows for the current page
    rows = [page_results[i:i+num_cols] for i in range(0, len(page_results), num_cols)]
    
    for row in rows:
        cols = st.columns(num_cols)
        
        for i, result in enumerate(row):
            with cols[i]:
                smiles = result['SMILES']
                img = smiles_to_image(smiles)
                if img:
                    st.image(img, caption=f"{result['Compound_ID']} - Affinity: {result['Binding_Affinity']}")
                st.write(f"**SMILES:** {smiles[:30]}...")
                
                # Add a button to view full details
                if st.button(f"View Details", key=f"details_{start_idx+i}"):
                    st.session_state.selected_compound = result

# Show detailed view if a compound is selected
if 'selected_compound' in st.session_state:
    st.header(f"Compound Details: {st.session_state.selected_compound['Compound_ID']}")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        img = smiles_to_image(st.session_state.selected_compound['SMILES'], size=(400, 300))
        if img:
            st.image(img)
    
    with col2:
        # Display all properties in a table
        property_df = pd.DataFrame({
            'Property': list(st.session_state.selected_compound.keys()),
            'Value': list(st.session_state.selected_compound.values())
        })
        st.table(property_df)
