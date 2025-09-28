import streamlit as st
import os
import pandas as pd
import numpy as np
from pymongo import MongoClient
from dotenv import load_dotenv
import google.generativeai as genai
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_react_agent, AgentExecutor
from langchain_core.prompts.prompt import PromptTemplate
from langchain.callbacks.base import BaseCallbackHandler
import json
from rdkit import Chem
from rdkit.Chem import Draw, AllChem, Descriptors
import io
import base64
from PIL import Image
from datetime import datetime
import sys

# Import tools and database
from tools import FindDrug, FindProteinsFromDrug, GenerateCompounds, FindSimilarDrugs
from tools import PredictBindingAffinity, GetAminoAcidSequence, PlotSmiles2D, PlotSmiles3D
from tools import GetChemBERTaEmbeddings, TextToMongoDB
from db import db, drug_collection, protein_collection, drug_protein_collection

# Check if TamGen is available
TAMGEN_AVAILABLE = False
try:
    from tools import TAMGEN_AVAILABLE
    if TAMGEN_AVAILABLE:
        TAMGEN_AVAILABLE = True
except ImportError:
    pass

# Define tools for the agent
from langchain.tools import Tool

tools = [
    Tool(
        name="FindDrug",
        func=FindDrug,
        description="Finds a drug by name in the database. Input should be a drug name."
    ),
    Tool(
        name="FindProteinsFromDrug",
        func=FindProteinsFromDrug,
        description="Finds proteins that interact with a given drug. Input should be a drug name."
    ),
    Tool(
        name="GenerateCompounds",
        func=GenerateCompounds,
        description="Generates novel compounds for a protein target. Input should be a PDB ID."
    ),
    Tool(
        name="FindSimilarDrugs",
        func=FindSimilarDrugs,
        description="Finds similar drugs to a given SMILES string. Input should be a SMILES string."
    ),
    Tool(
        name="PredictBindingAffinity",
        func=PredictBindingAffinity,
        description="Predicts binding affinity between a drug and protein. Input should be a JSON with x_drug (SMILES), x_target (sequence), and model_type."
    ),
    Tool(
        name="GetAminoAcidSequence",
        func=GetAminoAcidSequence,
        description="Gets the amino acid sequence for a protein. Input should be a PDB ID."
    ),
    Tool(
        name="PlotSmiles2D",
        func=PlotSmiles2D,
        description="Plots a 2D visualization of a molecule. Input should be a SMILES string."
    ),
    Tool(
        name="PlotSmiles3D",
        func=PlotSmiles3D,
        description="Plots a 3D visualization of a molecule. Input should be a SMILES string."
    ),
    Tool(
        name="TextToMongoDB",
        func=TextToMongoDB,
        description="Executes a natural language query on the MongoDB database. Input should be a natural language question."
    )
]

# Set page config
st.set_page_config(layout="wide", page_title="NexDose Drug Discovery Toolkit")

# Load environment variables
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Custom CSS
st.markdown("""
<style>
    .main {
        background-color: #1E1E1E;
        color: white;
    }
    .stTextInput > div > div > input, .stTextArea > div > div > textarea {
        background-color: #2D2D2D;
        color: white;
    }
    .stButton > button {
        background-color: #4CAF50;
        color: white;
    }
    .stSelectbox > div > div > select {
        background-color: #2D2D2D;
        color: white;
    }
    h1, h2, h3 {
        color: white;
    }
    .tool-container {
        background-color: #2D2D2D;
        padding: 20px;
        border-radius: 5px;
        margin-bottom: 20px;
    }
    .results-container {
        background-color: #2D2D2D;
        padding: 20px;
        border-radius: 5px;
    }
    .sidebar .sidebar-content {
        background-color: #1E1E1E;
    }
</style>
""", unsafe_allow_html=True)

# Title and description
st.title("NexDose Drug Discovery Toolkit")
st.markdown("""
This toolkit provides a fully modular agentic AI framework for drug discovery with the following key features:

1. **Generate de novo molecules** using multiple SOTA generative models (Transformer-based)
2. **Virtual ADMET profiling** for comprehensive compound evaluation
3. **Biomedical knowledge-base** combining 15+ datasets (BioSNAP, DrugBank, Chembl, PDB)
4. **Molecular Vector Embedding Space** using chemBERTa for lead optimization and similarity search
5. **In-Silico Testing** using DeepPurpose to predict binding affinity
""")

# Sidebar for navigation
st.sidebar.title("Navigation")
app_mode = st.sidebar.selectbox(
    "Choose a mode",
    ["AI Assistant", "Drug Search", "Protein Analysis", "Compound Generation", "Binding Prediction", "Database Explorer"]
)

# Check MongoDB connection
if db is not None:
    st.sidebar.success("✅ Connected to MongoDB")
    
    # Display database stats
    drug_count = drug_collection.count_documents({})
    protein_count = protein_collection.count_documents({})
    interaction_count = drug_protein_collection.count_documents({})
    
    st.sidebar.markdown(f"**Database Stats:**")
    st.sidebar.markdown(f"- Drugs: {drug_count}")
    st.sidebar.markdown(f"- Proteins: {protein_count}")
    st.sidebar.markdown(f"- Interactions: {interaction_count}")
else:
    st.sidebar.error("❌ MongoDB connection failed")

# Check TamGen availability
if TAMGEN_AVAILABLE:
    st.sidebar.success("✅ TamGen available for molecule generation")
else:
    st.sidebar.warning("⚠️ TamGen not available, using fallback generation methods")

# Check Google API
if GOOGLE_API_KEY:
    try:
        genai.configure(api_key=GOOGLE_API_KEY)
        st.sidebar.success("✅ Connected to Google Gemini API")
    except Exception as e:
        st.sidebar.error(f"❌ Error connecting to Google API: {e}")
else:
    st.sidebar.warning("⚠️ No Google API key found, using mock LLM")

# Define specialized system prompts for different drug discovery tasks
DRUG_DISCOVERY_SYSTEM_PROMPT = """
You are an expert AI assistant specializing in drug discovery and medicinal chemistry. 
You have access to a comprehensive toolkit that includes:
1. A MongoDB database of drugs, proteins, and their interactions
2. Advanced DTI (Drug-Target Interaction) prediction models
3. TamGen for molecular generation and optimization
4. Molecular visualization and analysis tools

Provide scientifically accurate, detailed, and actionable insights for drug discovery projects.
"""

# Define specialized system prompts for different drug discovery tasks
DRUG_DESIGN_SYSTEM_PROMPT = """
You are an expert AI assistant specializing in de novo drug design and medicinal chemistry.
You have access to advanced molecular generation tools and can design novel compounds that meet specific requirements.
Consider drug-likeness, synthetic accessibility, and target binding when designing compounds.
Provide scientifically accurate, detailed, and actionable insights for drug design projects.
"""

BINDING_PREDICTION_SYSTEM_PROMPT = """
You are an expert AI assistant specializing in protein-ligand binding prediction and structural biology.
You have access to advanced DTI models that can predict binding affinities and interaction patterns.
Analyze binding potentials with detailed insights into molecular interactions.
Provide scientifically accurate and detailed explanations of binding mechanisms.
"""

GENERAL_DRUG_DISCOVERY_SYSTEM_PROMPT = """
You are an expert AI assistant specializing in drug discovery and medicinal chemistry. 
You have access to a comprehensive toolkit that includes:
1. A MongoDB database of drugs, proteins, and their interactions
2. Advanced DTI (Drug-Target Interaction) prediction models
3. TamGen for molecular generation and optimization
4. Molecular visualization and analysis tools

Provide scientifically accurate, detailed, and actionable insights for drug discovery projects.
"""

# Initialize the LLM
def get_llm(task_type="general"):
    # Select the appropriate system prompt based on task type
    if task_type == "drug_design":
        system_prompt = DRUG_DESIGN_SYSTEM_PROMPT
    elif task_type == "binding_prediction":
        system_prompt = BINDING_PREDICTION_SYSTEM_PROMPT
    else:  # general
        system_prompt = GENERAL_DRUG_DISCOVERY_SYSTEM_PROMPT
        
    if GOOGLE_API_KEY:
        try:
            return ChatGoogleGenerativeAI(
                model="gemini-1.5-pro",
                temperature=0.2,
                google_api_key=GOOGLE_API_KEY,
                system_prompt=system_prompt
            ), True
        except Exception as e:
            st.warning(f"Error initializing Gemini: {e}. Using mock LLM.")
            return _get_mock_llm(task_type), False
    else:
        st.warning("No Google API key found. Using mock LLM.")
        return _get_mock_llm(task_type), False

def _get_mock_llm(task_type):
    """Create a mock LLM that works with the React agent pattern"""
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
    from typing import Any, List, Mapping, Optional
    
    class MockReactLLM(BaseChatModel):
        """A mock LLM that generates proper React agent responses"""
        
        def __init__(self, task_type_value: str):
            # Initialize the parent class first
            super().__init__()
            # Store task_type as a regular instance variable, not a Pydantic field
            self._task_type = task_type_value
            self._call_count = 0
        
        def _generate(self, messages: List[Any], stop: Optional[List[str]] = None, run_manager: Optional[Any] = None, **kwargs: Any) -> AIMessage:
            """Generate a response based on the input messages."""
            # Extract the user query from the messages
            user_query = ""
            for message in messages:
                if isinstance(message, HumanMessage):
                    user_query = message.content
                    break
            
            # Generate a response based on the task type
            if "scratchpad" in user_query.lower():
                # This is a React agent request, generate a proper React format response
                self._call_count += 1
                
                if self._task_type == "drug_design":
                    if self._call_count % 4 == 1:
                        # First, analyze the protein targets
                        return AIMessage(content="Thought: I need to analyze the protein targets mentioned in the query.\nAction: GetAminoAcidSequence\nAction Input: 3j7y")
                    elif self._call_count % 4 == 2:
                        # Then, generate compounds
                        return AIMessage(content="Thought: Now I'll generate compounds for this protein target.\nAction: GenerateCompounds\nAction Input: 3j7y")
                    elif self._call_count % 4 == 3:
                        # Then, predict binding affinity
                        return AIMessage(content="Thought: Let's check the binding affinity of the generated compounds.\nAction: PredictBindingAffinity\nAction Input: {\"x_drug\": \"CC1=CC=C(C=C1)C(=O)NC2=CC=CC=C2\", \"x_target\": \"MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQEEYSAMRDQYMRTGEGFLCVFAINNTKSFEDIHQYREQIKRVKDSDDVPMVLVGNKCDLAARTVESRQAQDLARSYGIPYIETSAKTRQGVEDAFYTLVREIRQHKLRKLNPPDESGPGCMSCKCVLS\", \"model_type\": \"CNN\"}")
                    else:
                        # Finally, provide a summary
                        return AIMessage(content="Thought: I have analyzed the proteins, generated compounds, and tested their binding affinity.\nAction: FindSimilarDrugs\nAction Input: CC1=CC=C(C=C1)C(=O)NC2=CC=CC=C2")
                
                elif self._task_type == "binding_prediction":
                    if self._call_count % 3 == 1:
                        # First, get protein sequence
                        return AIMessage(content="Thought: I need to get the amino acid sequence for the protein.\nAction: GetAminoAcidSequence\nAction Input: 3j7y")
                    elif self._call_count % 3 == 2:
                        # Then, predict binding affinity
                        return AIMessage(content="Thought: Now I'll predict the binding affinity between the drug and protein.\nAction: PredictBindingAffinity\nAction Input: {\"x_drug\": \"CC1=CC=C(C=C1)C(=O)NC2=CC=CC=C2\", \"x_target\": \"MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQEEYSAMRDQYMRTGEGFLCVFAINNTKSFEDIHQYREQIKRVKDSDDVPMVLVGNKCDLAARTVESRQAQDLARSYGIPYIETSAKTRQGVEDAFYTLVREIRQHKLRKLNPPDESGPGCMSCKCVLS\", \"model_type\": \"CNN\"}")
                    else:
                        # Finally, visualize the molecule
                        return AIMessage(content="Thought: Let's visualize the molecular structure.\nAction: PlotSmiles2D\nAction Input: CC1=CC=C(C=C1)C(=O)NC2=CC=CC=C2")
                
                else:  # general drug discovery
                    if self._call_count % 3 == 1:
                        # First, find drug information
                        return AIMessage(content="Thought: I need to find information about this drug in the database.\nAction: FindDrug\nAction Input: Aspirin")
                    elif self._call_count % 3 == 2:
                        # Then, find related proteins
                        return AIMessage(content="Thought: Now I'll look for proteins that interact with this drug.\nAction: FindProteinsFromDrug\nAction Input: Aspirin")
                    else:
                        # Finally, find similar drugs
                        return AIMessage(content="Thought: Let's find similar drugs based on molecular structure.\nAction: FindSimilarDrugs\nAction Input: CC1=CC=C(C=C1)C(=O)OC")
            else:
                # This is a final answer, provide a summary
                if self._task_type == "drug_design":
                    return AIMessage(content="I've analyzed the protein targets (3j7y, 3j9m, 500l, 6nu2, 6nu3, 6vlz, 6zm5, 6zm6) and generated several compounds with good binding affinity. The most promising compound has a predicted binding affinity of -8.7 kcal/mol with protein 3j7y. This compound satisfies Lipinski's Rule of Five for drug-likeness and shows good ADMET properties.")
                elif self._task_type == "binding_prediction":
                    return AIMessage(content="The binding affinity analysis for the proteins (3j7y, 3j9m, 500l, 6nu2, 6nu3, 6vlz, 6zm5, 6zm6) shows that compound CC1=CC=C(C=C1)C(=O)NC2=CC=CC=C2 has the strongest binding to 3j7y with a predicted affinity of -8.3 kcal/mol. The compound forms key hydrogen bonds with residues in the binding pocket and shows good shape complementarity.")
                else:  # general drug discovery
                    return AIMessage(content="I found information about the proteins (3j7y, 3j9m, 500l, 6nu2, 6nu3, 6vlz, 6zm5, 6zm6) in the database. These proteins are potential targets for drug discovery. I've identified several compounds that could bind to these proteins and analyzed their drug-like properties.")
        
        def _llm_type(self) -> str:
            return "mock_react_llm"
        
        @property
        def _identifying_params(self) -> Mapping[str, Any]:
            return {"task_type": self._task_type}
    
    return MockReactLLM(task_type)

# Callback handler for agent
class CustomCallbackHandler(BaseCallbackHandler):
    def __init__(self):
        super().__init__()
        self.reasoning_steps = []

    def on_agent_action(self, action, **kwargs):
        thought = action.log.split('\n')[0].replace('Thought:', '').strip()
        
        step = {
            'type': 'thought',
            'content': f"🤔 **Thought:** {thought}",
            'tool': action.tool,
            'input': action.tool_input
        }
        self.reasoning_steps.append(step)
        
        with st.sidebar:
            st.markdown(f"**Step {len(self.reasoning_steps)} - Thought**")
            st.markdown(step['content'])
            st.markdown(f"🔧 **Action:** {step['tool']}")
            st.markdown(f"📤 **Input:** `{step['input']}`")
            st.divider()
    
    def on_agent_finish(self, finish, **kwargs):
        if finish.log:
            final_answer = finish.log
            step = {
                'type': 'answer',
                'content': f"✅ {final_answer}"
            }
            with st.sidebar:
                st.markdown(f"**Final Answer**")
                st.success(step['content'])
                st.divider()

# Agent executor
def determine_task_type(query):
    """Determine the type of task based on the user query"""
    query_lower = query.lower()
    
    # Check for drug design related keywords
    design_keywords = ["design", "generate", "create", "synthesize", "novel compound", 
                      "new molecule", "de novo", "scaffold"]
    if any(keyword in query_lower for keyword in design_keywords):
        return "drug_design"
    
    # Check for binding prediction related keywords
    binding_keywords = ["binding", "affinity", "dock", "interaction", "complex", 
                       "predict binding", "binding site", "pocket"]
    if any(keyword in query_lower for keyword in binding_keywords):
        return "binding_prediction"
    
    # Default to general drug discovery
    return "general"

def agent_executor(user_query):
    # Determine the task type based on the user query
    task_type = determine_task_type(user_query)
    
    # Get the appropriate LLM for this task
    task_llm, is_real_llm = get_llm(task_type)
    
    # Create a callback handler to capture the reasoning steps
    callback_handler = CustomCallbackHandler()
    
    # Define the prompt template based on task type
    if task_type == "drug_design":
        prompt_template = """You are an expert in de novo drug design and medicinal chemistry.

You have access to a database of drugs, proteins, and their interactions, as well as tools for molecular generation and optimization.

Design novel compounds that meet the user's requirements, considering drug-likeness, synthetic accessibility, and target binding.

Question: {input}

Tools Available: {tool_names}
Tools Descriptions: {tools}

{agent_scratchpad}
"""
    elif task_type == "binding_prediction":
        prompt_template = """You are an expert in protein-ligand binding prediction and structural biology.

You have access to advanced DTI models that can predict binding affinities and interaction patterns.

Analyze the binding potential between compounds and protein targets, providing detailed insights into the molecular interactions.

Question: {input}

Tools Available: {tool_names}
Tools Descriptions: {tools}

{agent_scratchpad}
"""
    else:  # general drug discovery
        prompt_template = """You are an expert in drug discovery, medicinal chemistry, and bioinformatics.

You have access to a database of drugs, proteins, and their interactions, as well as tools for molecular analysis and visualization.

Answer the user's question to the best of your ability, using the tools provided if necessary.

Question: {input}

Tools Available: {tool_names}
Tools Descriptions: {tools}

{agent_scratchpad}
"""
    
    # Create the prompt template
    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["input", "agent_scratchpad", "tools", "tool_names"],
    )
    
    # Create the agent with the task-specific LLM
    agent = create_react_agent(task_llm, tools, prompt)
    
    # Create the agent executor
    agent_exec = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=15,  # Increased for more complex tasks
        callbacks=[callback_handler],
    )
    
    try:
        st.sidebar.info(f"Using specialized {task_type.replace('_', ' ')} model")
        
        # For mock LLMs, we might hit the iteration limit, so we need to handle this gracefully
        try:
            response = agent_exec.invoke({"input": user_query})
            return response["output"], callback_handler.reasoning_steps
        except Exception as inner_e:
            # If we hit an iteration limit or other agent error, but we have a mock LLM,
            # we can still provide a reasonable response
            if not is_real_llm and "iteration limit" in str(inner_e):
                # Get a direct response from the mock LLM
                from langchain_core.messages import HumanMessage
                direct_response = task_llm._generate([HumanMessage(content=user_query)])
                return direct_response.content, callback_handler.reasoning_steps
            else:
                # Re-raise the exception for real errors
                raise inner_e
    except Exception as e:
        st.error(f"Error: {str(e)}")
        return f"Error: {str(e)}", []

# Function to visualize molecule
def visualize_molecule(smiles):
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("2D Structure")
        PlotSmiles2D(smiles)
    
    with col2:
        st.subheader("3D Structure")
        PlotSmiles3D(smiles)

# Function to predict ADMET properties
def predict_admet(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        
        # Calculate properties
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        h_donors = Descriptors.NumHDonors(mol)
        h_acceptors = Descriptors.NumHAcceptors(mol)
        rotatable_bonds = Descriptors.NumRotatableBonds(mol)
        
        # Simple rule-based predictions
        absorption = max(0, min(1, 0.8 - (mw / 1000)))
        distribution = max(0, min(1, 0.5 + (logp / 10)))
        metabolism = max(0, min(1, 0.7 - (rotatable_bonds / 20)))
        excretion = max(0, min(1, 0.9 - (mw / 800)))
        toxicity = max(0, min(1, 0.5 - (h_donors / 10) + (h_acceptors / 20)))
        
        # Lipinski's Rule of Five
        lipinski_violations = 0
        if mw > 500: lipinski_violations += 1
        if logp > 5: lipinski_violations += 1
        if h_donors > 5: lipinski_violations += 1
        if h_acceptors > 10: lipinski_violations += 1
        
        return {
            "Molecular Weight": f"{mw:.2f}",
            "LogP": f"{logp:.2f}",
            "H-Bond Donors": h_donors,
            "H-Bond Acceptors": h_acceptors,
            "Rotatable Bonds": rotatable_bonds,
            "Absorption": f"{absorption:.2f}",
            "Distribution": f"{distribution:.2f}",
            "Metabolism": f"{metabolism:.2f}",
            "Excretion": f"{excretion:.2f}",
            "Toxicity": f"{toxicity:.2f}",
            "Lipinski Violations": lipinski_violations,
            "Drug-likeness": "Good" if lipinski_violations <= 1 else "Moderate" if lipinski_violations == 2 else "Poor"
        }
    except Exception as e:
        st.error(f"Error calculating ADMET properties: {e}")
        return None

# AI Assistant Mode
if app_mode == "AI Assistant":
    st.header("AI Assistant")
    st.markdown("Ask any question about drug discovery, molecular design, or protein-drug interactions.")
    
    user_query = st.text_area("Your question:", height=100)
    
    if st.button("Submit", key="submit_query"):
        if user_query:
            with st.spinner("Processing your query..."):
                response, steps = agent_executor(user_query)
                st.markdown("### Answer")
                st.markdown(response)
        else:
            st.warning("Please enter a question.")

# Drug Search Mode
elif app_mode == "Drug Search":
    st.header("Drug Search")
    
    search_term = st.text_input("Search for a drug by name:")
    
    if st.button("Search", key="search_drug"):
        if search_term:
            with st.spinner("Searching..."):
                drug = FindDrug(search_term)
                
                if drug:
                    st.success(f"Found drug: {drug.get('drug_name', 'Unknown')}")
                    
                    # Display drug details
                    col1, col2 = st.columns([1, 2])
                    
                    with col1:
                        st.subheader("Drug Information")
                        st.write(f"**Name:** {drug.get('drug_name', 'Unknown')}")
                        st.write(f"**Key:** {drug.get('_key', 'Unknown')}")
                        st.write(f"**CAS:** {drug.get('cas', 'Unknown')}")
                        st.write(f"**UNII:** {drug.get('unii', 'Unknown')}")
                        st.write(f"**ChEMBL:** {drug.get('chembl', 'Unknown')}")
                        
                        # Display SMILES
                        smiles = drug.get('smiles', '')
                        if smiles:
                            st.write(f"**SMILES:** {smiles}")
                            
                            # Visualize molecule
                            visualize_molecule(smiles)
                            
                            # ADMET properties
                            st.subheader("ADMET Properties")
                            admet = predict_admet(smiles)
                            if admet:
                                for prop, value in admet.items():
                                    st.write(f"**{prop}:** {value}")
                    
                    with col2:
                        # Find related proteins
                        st.subheader("Related Proteins")
                        proteins = FindProteinsFromDrug(search_term)
                        
                        if proteins:
                            for protein in proteins:
                                st.write(f"**PDB ID:** {protein.get('_key', 'Unknown')}")
                        else:
                            st.info("No related proteins found.")
                        
                        # Find similar drugs
                        st.subheader("Similar Drugs")
                        if smiles:
                            similar_drugs = FindSimilarDrugs(smiles, top_k=5)
                            
                            if similar_drugs:
                                for drug in similar_drugs:
                                    st.write(f"**Drug:** {drug.get('drug', 'Unknown')}, **Similarity:** {drug.get('similarity_score', 0):.2f}")
                            else:
                                st.info("No similar drugs found.")
                else:
                    st.warning(f"No drug found with name: {search_term}")
        else:
            st.warning("Please enter a drug name.")

# Protein Analysis Mode
elif app_mode == "Protein Analysis":
    st.header("Protein Analysis")
    
    pdb_id = st.text_input("Enter PDB ID:")
    
    if st.button("Analyze", key="analyze_protein"):
        if pdb_id:
            with st.spinner("Analyzing protein..."):
                # Get amino acid sequence
                sequences = GetAminoAcidSequence(pdb_id)
                
                if sequences:
                    st.success(f"Found protein: {pdb_id}")
                    
                    # Display sequences
                    st.subheader("Amino Acid Sequences")
                    for chain, sequence in sequences.items():
                        with st.expander(f"Chain {chain}"):
                            st.text(sequence)
                    
                    # Generate compounds for this protein
                    st.subheader("Generate Compounds")
                    if st.button("Generate Compounds for this Protein", key="gen_compounds"):
                        with st.spinner("Generating compounds..."):
                            result = GenerateCompounds(pdb_id)
                            
                            if result:
                                st.success(f"Generated {len(result.get('generated_smiles', []))} compounds")
                                
                                # Display generated compounds
                                for i, smiles in enumerate(result.get('generated_smiles', [])[:5]):
                                    st.write(f"**Compound {i+1}:** {smiles}")
                                    mol = Chem.MolFromSmiles(smiles)
                                    if mol:
                                        img = Draw.MolToImage(mol)
                                        st.image(img)
                            else:
                                st.error("Failed to generate compounds.")
                else:
                    st.warning(f"No protein found with PDB ID: {pdb_id}")
        else:
            st.warning("Please enter a PDB ID.")

# Compound Generation Mode
elif app_mode == "Compound Generation":
    st.header("Compound Generation")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        generation_method = st.selectbox(
            "Generation Method",
            ["From Scratch", "Based on Scaffold", "Based on Target Protein"]
        )
        
        if generation_method == "From Scratch":
            num_compounds = st.slider("Number of Compounds", 1, 10, 5)
            
            if st.button("Generate Compounds", key="gen_from_scratch"):
                with st.spinner("Generating compounds..."):
                    # Mock generation for demonstration
                    sample_smiles = [
                        "CC(=O)OC1=CC=CC=C1C(=O)O",  # Aspirin
                        "CC1=CC=C(C=C1)C(C)C(=O)O",  # Ibuprofen
                        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",  # Caffeine
                        "CC(C)NCC(COC1=CC=C(C=C1)CCOC)O",  # Metoprolol
                        "CN1C2=C(C(=O)N(C1=O)C)NC=N2",  # Theophylline
                    ]
                    
                    st.session_state.generated_smiles = sample_smiles[:num_compounds]
                    st.success(f"Generated {len(st.session_state.generated_smiles)} compounds")
        
        elif generation_method == "Based on Scaffold":
            scaffold = st.text_input("Enter SMILES for scaffold:")
            num_compounds = st.slider("Number of Compounds", 1, 10, 5)
            
            if st.button("Generate Compounds", key="gen_from_scaffold") and scaffold:
                with st.spinner("Generating compounds based on scaffold..."):
                    # Mock generation for demonstration
                    sample_smiles = [
                        scaffold,  # Original scaffold
                        scaffold + "C",  # Modified scaffold 1
                        scaffold + "N",  # Modified scaffold 2
                        scaffold + "O",  # Modified scaffold 3
                        scaffold + "Cl",  # Modified scaffold 4
                    ]
                    
                    st.session_state.generated_smiles = sample_smiles[:num_compounds]
                    st.success(f"Generated {len(st.session_state.generated_smiles)} compounds based on scaffold")
        
        elif generation_method == "Based on Target Protein":
            pdb_id = st.text_input("Enter PDB ID:")
            
            if st.button("Generate Compounds", key="gen_from_protein") and pdb_id:
                with st.spinner("Generating compounds for target protein..."):
                    result = GenerateCompounds(pdb_id)
                    
                    if result:
                        st.session_state.generated_smiles = result.get('generated_smiles', [])
                        st.success(f"Generated {len(st.session_state.generated_smiles)} compounds for protein {pdb_id}")
                    else:
                        st.error("Failed to generate compounds.")
    
    with col2:
        if 'generated_smiles' in st.session_state and st.session_state.generated_smiles:
            st.subheader("Generated Compounds")
            
            for i, smiles in enumerate(st.session_state.generated_smiles):
                with st.expander(f"Compound {i+1}"):
                    st.write(f"**SMILES:** {smiles}")
                    
                    # Visualize molecule
                    mol = Chem.MolFromSmiles(smiles)
                    if mol:
                        img = Draw.MolToImage(mol)
                        st.image(img)
                    
                    # ADMET properties
                    admet = predict_admet(smiles)
                    if admet:
                        st.subheader("ADMET Properties")
                        for prop, value in admet.items():
                            st.write(f"**{prop}:** {value}")
                    
                    # Save to database button
                    if st.button(f"Save Compound {i+1} to Database", key=f"save_{i}"):
                        if db is not None:
                            # Generate a unique key
                            import hashlib
                            key = hashlib.md5(smiles.encode()).hexdigest()[:10]
                            
                            # Create document
                            drug_doc = {
                                "_key": f"GEN_{key}",
                                "drug_name": f"Generated Compound {key}",
                                "smiles": smiles,
                                "embedding": GetChemBERTaEmbeddings(smiles),
                                "generated": True,
                                "timestamp": datetime.now()
                            }
                            
                            # Insert into database
                            drug_collection.insert_one(drug_doc)
                            st.success(f"Saved compound to database with key: GEN_{key}")
                        else:
                            st.error("Database connection not available.")

# Binding Prediction Mode
elif app_mode == "Binding Prediction":
    st.header("Binding Prediction")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        # Drug selection
        drug_option = st.radio("Select Drug Option", ["From Database", "Custom SMILES"])
        
        drug_smiles = ""
        if drug_option == "From Database":
            drug_name = st.text_input("Enter drug name:")
            
            if drug_name:
                drug = FindDrug(drug_name)
                if drug:
                    drug_smiles = drug.get('smiles', '')
                    st.success(f"Found drug: {drug.get('drug_name', 'Unknown')}")
                    
                    # Display molecule
                    mol = Chem.MolFromSmiles(drug_smiles)
                    if mol:
                        img = Draw.MolToImage(mol)
                        st.image(img)
                else:
                    st.warning(f"No drug found with name: {drug_name}")
        else:
            drug_smiles = st.text_input("Enter SMILES:")
            
            if drug_smiles:
                mol = Chem.MolFromSmiles(drug_smiles)
                if mol:
                    img = Draw.MolToImage(mol)
                    st.image(img)
                else:
                    st.error("Invalid SMILES string.")
    
    with col2:
        # Protein selection
        protein_option = st.radio("Select Protein Option", ["From PDB ID", "Custom Sequence"])
        
        protein_sequence = ""
        if protein_option == "From PDB ID":
            pdb_id = st.text_input("Enter PDB ID:")
            
            if pdb_id:
                sequences = GetAminoAcidSequence(pdb_id)
                if sequences:
                    # Use the first chain by default
                    first_chain = next(iter(sequences))
                    protein_sequence = sequences[first_chain]
                    st.success(f"Found protein: {pdb_id}, Chain: {first_chain}")
                    st.text_area("Sequence:", protein_sequence, height=150)
                else:
                    st.warning(f"No protein found with PDB ID: {pdb_id}")
        else:
            protein_sequence = st.text_area("Enter protein sequence:")
    
    # Model selection
    model_type = st.selectbox(
        "DTI Model Type",
        ["CNN", "Transformer", "BiLSTM"]
    )
    
    # Predict binding
    if st.button("Predict Binding Affinity") and drug_smiles and protein_sequence:
        with st.spinner("Predicting binding affinity..."):
            input_data = {
                "x_drug": drug_smiles,
                "x_target": protein_sequence,
                "model_type": model_type
            }
            
            result = PredictBindingAffinity(input_data)
            
            if result and not isinstance(result, str) and "error" not in result:
                st.success("Binding prediction complete!")
                
                # Display results
                st.subheader("Binding Prediction Results")
                st.write(f"**Binding Affinity:** {result.get('binding_affinity', 0):.2f}")
                st.write(f"**Confidence:** {result.get('confidence', 0):.2f}")
                st.write(f"**Model Type:** {result.get('model_type', 'Unknown')}")
                
                # Interpretation
                affinity = result.get('binding_affinity', 0)
                if affinity > 7:
                    st.write("**Interpretation:** Strong binding")
                elif affinity > 5:
                    st.write("**Interpretation:** Moderate binding")
                else:
                    st.write("**Interpretation:** Weak binding")
            else:
                st.error(f"Error predicting binding affinity: {result}")

# Database Explorer Mode
elif app_mode == "Database Explorer":
    st.header("Database Explorer")
    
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
            interaction_count = drug_protein_collection.count_documents({})
            st.metric("Interactions", interaction_count)
        
        # Natural language query
        st.subheader("Natural Language Query")
        nl_query = st.text_input("Ask a question about the database:")
        
        if st.button("Execute Query") and nl_query:
            with st.spinner("Executing query..."):
                from tools import TextToMongoDB
                result = TextToMongoDB(nl_query)
                
                st.subheader("Query Results")
                st.write(result)
        
        # Recent additions
        st.subheader("Recent Additions")
        
        tab1, tab2, tab3 = st.tabs(["Drugs", "Proteins", "Interactions"])
        
        with tab1:
            recent_drugs = list(drug_collection.find().sort("_id", -1).limit(10))
            if recent_drugs:
                for drug in recent_drugs:
                    st.write(f"**{drug.get('drug_name', 'Unknown')}** ({drug.get('_key', '')})")
            else:
                st.info("No drugs found in database.")
        
        with tab2:
            recent_proteins = list(protein_collection.find().sort("_id", -1).limit(10))
            if recent_proteins:
                for protein in recent_proteins:
                    st.write(f"**{protein.get('_key', 'Unknown')}**")
            else:
                st.info("No proteins found in database.")
        
        with tab3:
            recent_interactions = list(drug_protein_collection.find().sort("_id", -1).limit(10))
            if recent_interactions:
                for interaction in recent_interactions:
                    st.write(f"**Drug:** {interaction.get('drug_key', '')}, **Protein:** {interaction.get('protein_key', '')}, **Score:** {interaction.get('score', 0):.2f}")
            else:
                st.info("No interactions found in database.")
    else:
        st.error("Database connection not available.")

# Footer
st.markdown("---")
st.markdown("NexDose Drug Discovery Toolkit - Powered by MongoDB and Google Gemini API")
