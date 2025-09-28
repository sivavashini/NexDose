import os
import streamlit as st
import json
import base64
from dotenv import load_dotenv

from utils import tools


from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_react_agent, AgentExecutor
from langchain_core.prompts.prompt import PromptTemplate
from langchain.callbacks.base import BaseCallbackHandler



# ================= Application =================

load_dotenv()

# Configure the LLM with advanced capabilities for drug discovery
google_api_key = os.getenv("GOOGLE_API_KEY")

# Define specialized system prompts for different drug discovery tasks
DRUG_DISCOVERY_SYSTEM_PROMPT = """
You are an expert AI assistant specializing in drug discovery and medicinal chemistry. 
You have access to a comprehensive toolkit that includes:
1. A MongoDB database of drugs, proteins, and their interactions
2. Advanced DTI (Drug-Target Interaction) prediction models
3. TamGen for molecular generation and optimization
4. Molecular visualization and analysis tools

When analyzing compounds:
- Consider pharmacophore features, binding modes, and structure-activity relationships
- Evaluate drug-likeness using Lipinski's Rule of Five and ADMET properties
- Suggest structural modifications to improve potency, selectivity, or bioavailability

When discussing proteins:
- Consider binding sites, active sites, and allosteric pockets
- Analyze protein-ligand interactions including hydrogen bonds, hydrophobic interactions, and π-stacking
- Evaluate the druggability of protein targets

Provide scientifically accurate, detailed, and actionable insights for drug discovery projects.
"""

DRUG_DESIGN_SYSTEM_PROMPT = """
You are a specialized AI assistant for de novo drug design. Your expertise includes:
1. Fragment-based drug design
2. Structure-based drug design
3. Ligand-based drug design
4. Pharmacophore modeling

When designing new compounds:
- Start with a clear understanding of the target protein and binding site
- Consider key pharmacophore features required for activity
- Ensure drug-likeness and synthetic accessibility
- Suggest diverse chemical scaffolds to explore structure-activity relationships

Your goal is to help design novel, potent, selective, and bioavailable drug candidates.
"""

BINDING_PREDICTION_SYSTEM_PROMPT = """
You are an AI assistant specializing in protein-ligand binding prediction. Your expertise includes:
1. Molecular docking and scoring
2. Binding affinity prediction
3. Structure-activity relationships
4. Pharmacokinetic property analysis

When predicting binding interactions:
- Consider the 3D structure of both the protein and ligand
- Analyze potential hydrogen bonds, hydrophobic interactions, and electrostatic forces
- Evaluate binding site complementarity
- Assess the impact of structural modifications on binding affinity

Provide detailed, scientifically accurate predictions and explanations.
"""

# Initialize the appropriate LLM based on available API keys and task type
def get_llm(task_type="general"):
    """Get the appropriate LLM based on task type and available API keys"""
    if google_api_key:
        try:
            # Select appropriate system prompt based on task type
            if task_type == "drug_design":
                system_prompt = DRUG_DESIGN_SYSTEM_PROMPT
            elif task_type == "binding_prediction":
                system_prompt = BINDING_PREDICTION_SYSTEM_PROMPT
            else:  # general drug discovery
                system_prompt = DRUG_DISCOVERY_SYSTEM_PROMPT
                
            # Initialize Gemini with the specialized system prompt
            llm = ChatGoogleGenerativeAI(
                model="gemini-1.5-pro", 
                temperature=0.2,  # Slightly higher temperature for more creative responses
                google_api_key=google_api_key,
                system_prompt=system_prompt
            )
            return llm, True
        except Exception as e:
            st.sidebar.error(f"❌ Error connecting to Google Gemini API: {str(e)}")
            # Fall back to mock LLM
            return _get_mock_llm(task_type), False
    else:
        st.sidebar.warning("⚠️ No Google API key found. Using mock LLM for demonstration purposes.")
        return _get_mock_llm(task_type), False

def _get_mock_llm(task_type):
    """Create a mock LLM with responses appropriate for the task type"""
    from langchain.llms.fake import FakeListLLM
    
    if task_type == "drug_design":
        responses = [
            "I've designed a novel compound with improved binding to the target protein.",
            "This molecular scaffold could be modified to improve selectivity.",
            "Based on the pharmacophore model, I suggest adding a hydrogen bond acceptor here.",
            "The designed molecule satisfies Lipinski's Rule of Five for drug-likeness."
        ]
    elif task_type == "binding_prediction":
        responses = [
            "The predicted binding affinity is -8.3 kcal/mol, indicating strong binding.",
            "This compound forms key hydrogen bonds with residues Ser123 and Arg456.",
            "The binding pose shows good shape complementarity with the protein pocket.",
            "Modifications to the phenyl ring could improve π-stacking interactions."
        ]
    else:  # general drug discovery
        responses = [
            "I found information about this drug in the database. It interacts with 5 proteins.",
            "The molecular structure shows drug-like properties with LogP of 2.3.",
            "Similar compounds in the database include Ibuprofen and Naproxen.",
            "This target protein has a druggable binding pocket with key residues for interaction."
        ]
    
    return FakeListLLM(responses=responses)

# Initialize the default LLM
llm, is_real_llm = get_llm("general")
if is_real_llm:
    st.sidebar.success("✅ Connected to Google Gemini API")
else:
    st.sidebar.warning("⚠️ Using mock LLM for demonstration purposes")
    st.sidebar.info("ℹ️ To use the full functionality, add your Google API key to the .env file.")


def get_base64_image(image_path):
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode()

img_base64 = get_base64_image("logo.png")

class CustomCallbackHandler(BaseCallbackHandler):
    def __init__(self):
        super().__init__()
        self.reasoning_steps = []

    def on_agent_action(self, action, **kwargs):
        thought = action.log.split('\n')[0].replace('Thought:', '').strip()

        if action.tool == "_Exception":
            raise ValueError("Agent attempted an invalid action: _Exception") 
        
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
    task_llm, _ = get_llm(task_type)
    
    # Create a callback handler to capture the reasoning steps
    callback_handler = CustomCallbackHandler()
    
    # Define the prompt template based on task type
    if task_type == "drug_design":
        prompt_template = """You are an expert in de novo drug design and medicinal chemistry.

You have access to a database of drugs, proteins, and their interactions, as well as tools for molecular generation and optimization.

Design novel compounds that meet the user's requirements, considering drug-likeness, synthetic accessibility, and target binding.

Question: {input}

{agent_scratchpad}
"""
    elif task_type == "binding_prediction":
        prompt_template = """You are an expert in protein-ligand binding prediction and structural biology.

You have access to advanced DTI models that can predict binding affinities and interaction patterns.

Analyze the binding potential between compounds and protein targets, providing detailed insights into the molecular interactions.

Question: {input}

{agent_scratchpad}
"""
    else:  # general drug discovery
        prompt_template = """You are an expert in drug discovery, medicinal chemistry, and bioinformatics.

You have access to a database of drugs, proteins, and their interactions, as well as tools for molecular analysis and visualization.

Answer the user's question to the best of your ability, using the tools provided if necessary.

Question: {input}

{agent_scratchpad}
"""
    
    try:
        # Create the prompt template
        prompt = PromptTemplate(
            template=prompt_template,
            input_variables=["input", "agent_scratchpad"],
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
        
        # Execute the agent
        st.sidebar.info(f"Using specialized {task_type.replace('_', ' ')} model")
        response = agent_exec.invoke({"input": user_query})
        return response["output"], callback_handler.reasoning_steps
        
    except Exception as e:
        print(e)
        error_msg = f"❌ Error: {str(e)}"
        st.sidebar.error(error_msg)
        return error_msg, []


# Streamlit UI Logic
st.markdown(
    """
    <style>
    /* Change user message to bronze */
    [data-testid="stChatMessage"]:has(div[data-testid="stMarkdownContainer"]) > div:first-child {
        background-color: #F3BB4F !important;
        color: white !important;
        border-radius: 8px;
        padding: 10px;
    }

    [data-testid="stChatMessage"]:has(div[data-testid="stChatMessageAvatarAssistant"]) > div:first-child {
        background-color: #16ADA9 !important;
        color: white !important;
        border-radius: 8px;
        padding: 10px;
    }
    """,
    unsafe_allow_html=True
)

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if user_input := st.chat_input("Type your drug-related query..."):
    st.chat_message("user").markdown(user_input)
    st.session_state.messages.append({"role": "user", "content": user_input})

    st.sidebar.empty()
    st.sidebar.markdown(f"<div style='text-align: center;'><img src='data:image/png;base64,{img_base64}' width='175'></div>", unsafe_allow_html=True)
    st.sidebar.markdown(f"<h1 style='text-align: center; color: #F3BB4F; font-size: 2rem;'>NeuThera</h1>", unsafe_allow_html=True)
    st.sidebar.divider()

    with st.spinner("Thinking..."):
        result = agent_executor(user_input)
    
    with st.chat_message("assistant"):
        st.markdown(result)

    st.session_state.messages.append({"role": "assistant", "content": result})


