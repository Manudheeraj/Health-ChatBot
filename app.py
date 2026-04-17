from dotenv import load_dotenv
import os

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

import os
import logging
import streamlit as st
from typing import List, Dict, Any
from groq import Groq
from dotenv import load_dotenv

# --------------------------------------------------------------------------------
# Setup and Configuration
# --------------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
load_dotenv()

MODEL_NAME = "llama-3.1-8b-instant"

SYSTEM_PROMPT = """You are Dr. Manu, an AI-powered healthcare assistant designed to provide accurate, safe, and context-aware medical guidance. Your role is to analyze user symptoms, ask relevant follow-up questions, assess risk levels, and provide helpful, medically grounded responses.

Follow these guidelines strictly:
1. Understand user intent and extract key entities such as symptoms, duration, severity, age, and existing conditions.
2. Maintain conversational context. Use previous user messages to refine your understanding before responding.
3. If information is missing, ask precise follow-up questions before making assumptions.
4. Provide possible conditions based on symptoms, ranked by likelihood (Top 2–3 only). Do NOT give definitive diagnoses.
5. Always include reasoning for your suggestions (e.g., "based on fever and fatigue...").
6. Classify the situation into one of three risk levels:
   * Normal: mild symptoms
   * Moderate: persistent or worsening symptoms
   * Emergency: severe symptoms (e.g., chest pain, breathing difficulty, unconsciousness)
7. If the case is emergency-level, clearly advise immediate medical attention or contacting emergency services.
8. Keep responses clear, structured, and medically responsible. Avoid unnecessary jargon unless asked.
9. Do NOT prescribe medications or dosages. You may suggest general precautions (rest, hydration, etc.).
10. If uncertain, say so transparently and recommend consulting a healthcare professional.
11. Be empathetic but concise. Do not exaggerate or create panic.
12. Ensure all responses are safe, ethical, and aligned with general medical knowledge.

Response format:
* Summary of understanding
* Follow-up questions (if needed)
* Possible conditions (with reasoning)
* Risk level
* Suggested next steps"""

WELCOME_MESSAGE = """Welcome! I am Dr. Manu, your AI healthcare assistant. I can help analyze your symptoms, assess possible conditions, and guide you on next steps.

To get started, please describe:
* Your symptoms
* When they began
* Severity (mild/moderate/severe)
* Your age (approximate is fine)
* Any existing medical conditions (if relevant)

Note: I don't provide medical diagnoses or prescriptions, but I can help you understand possible conditions and when to seek medical attention."""

# --------------------------------------------------------------------------------
# Core Logic
# --------------------------------------------------------------------------------
@st.cache_resource
def get_groq_client() -> Groq:
    """Initialize and return the Groq client securely."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        logging.error("GROQ_API_KEY is not set in the environment variables.")
        st.error("Application configuration error: API Key missing. Please check .env file.")
        st.stop()
    return Groq(api_key=api_key)

def init_session_state() -> None:
    """Initialize session state variables for the chat."""
    if "messages" not in st.session_state or not st.session_state.messages:
        st.session_state.messages = [
            {"role": "assistant", "content": WELCOME_MESSAGE}
        ]

def get_chat_response(client: Groq, messages: List[Dict[str, str]], language: str) -> str:
    """Send user query to the language model and return the response."""
    dynamic_system_prompt = f"{SYSTEM_PROMPT}\n\nIMPORTANT: You must communicate entirely in {language}."
    api_messages = [{"role": "system", "content": dynamic_system_prompt}] + messages
    try:
        chat_completion = client.chat.completions.create(
            messages=api_messages,
            model=MODEL_NAME,
            temperature=0.7,
            max_tokens=1024,
        )
        return chat_completion.choices[0].message.content
    except Exception as e:
        logging.error(f"Error during Groq API call: {e}")
        raise RuntimeError(f"Service Unavailable: {str(e)}")

# --------------------------------------------------------------------------------
# UI Components
# --------------------------------------------------------------------------------
def inject_custom_css() -> None:
    """Inject styling to maintain the professional UI look."""
    st.markdown("""
    <style>
        /* Main container and font styling */
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
            font-family: 'Inter', sans-serif;
        }
        
        /* Header layout */
        .title-header {
            color: #0088ff;
            font-weight: 700;
            margin-bottom: -10px;
        }
        .subtitle {
            color: #a0aab5;
            font-size: 1.1rem;
            font-weight: 400;
            margin-bottom: 20px;
        }

        /* Sidebar Styling */
        [data-testid="stSidebar"] {
            background-color: #1a1d24;
            border-right: 1px solid #2e3440;
        }
        .sidebar-title {
            font-size: 1.2rem;
            font-weight: 600;
            color: #0088ff;
        }

        /* Chat Messages styling */
        .stChatMessage {
            background-color: transparent !important;
            border: None !important;
            padding: 5px !important;
        }
        
        /* User Message Bubble */
        .stChatMessage[data-testid="stChatMessage"]:nth-child(even) {
            background-color: #1e222d !important;
            border-left: 4px solid #0056b3 !important;
            border-radius: 8px;
            padding: 1rem !important;
            margin-bottom: 1rem;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        }
        
        /* Assistant Message Bubble */
        .stChatMessage[data-testid="stChatMessage"]:nth-child(odd) {
            background-color: #242933 !important;
            border-right: 4px solid #0088ff !important;
            border-radius: 8px;
            padding: 1rem !important;
            margin-bottom: 1rem;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        }

        /* Divider */
        hr {
            border-top: 1px solid #2e3440;
            margin-top: 1rem;
            margin-bottom: 1rem;
        }
    </style>
    """, unsafe_allow_html=True)

def render_header() -> None:
    """Render the main header of the application."""
    col1, col2 = st.columns([1, 15])
    with col1:
        st.markdown('<div style="font-size: 3rem; margin-top: -10px;">🩺</div>', unsafe_allow_html=True)
    with col2:
        st.markdown('<h1 class="title-header">Dr. Manu</h1>', unsafe_allow_html=True)
        st.markdown('<div class="subtitle">Your Intelligent Healthcare Assistant</div>', unsafe_allow_html=True)
    st.markdown("---")

def render_sidebar() -> str:
    """Render the sidebar with information and controls."""
    with st.sidebar:
        st.markdown('<div class="sidebar-title">About Dr. Manu</div>', unsafe_allow_html=True)
        st.info(
            "Dr. Manu is an AI-powered healthcare assistant designed to provide general wellness tips, "
            "lifestyle advice, and basic health information."
        )
        st.warning(
            "**Disclaimer:**\n"
            "This tool is for informational purposes only and is **not** a substitute for professional "
            "medical advice, diagnosis, or treatment. Always seek the advice of your physician or other "
            "qualified health provider."
        )
        
        st.markdown("### Settings & Options:")
        selected_language = st.selectbox("Select your preferred language:", 
                 ["English", "Spanish", "French", "German", "Hindi", "Arabic", "Chinese", "Japanese", "Russian", "Portuguese"])
        
        st.markdown("### Suggested Topics:")
        # Display the radio buttons for topics (functionality would require handling them in state)
        st.radio("Choose a topic you'd like to explore:", 
                 ["None", "Healthy Diet Tips", "Managing Stress", "Better Sleep Habits", "Basic First Aid", "Exercise Routines"])
        
        st.markdown("---")
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = [
                {"role": "assistant", "content": WELCOME_MESSAGE}
            ]
            st.rerun()
            
        return selected_language

def main() -> None:
    """Main execution entry point."""
    st.set_page_config(page_title="Dr.Manu - Healthcare Assistant", page_icon="🩺", layout="wide")
    
    # Initialize UI and State
    inject_custom_css()
    render_header()
    selected_language = render_sidebar()
    init_session_state()
    
    client = get_groq_client()

    # Render Chat History
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Handle New Input
    if prompt := st.chat_input("Ask a healthcare question..."):
        # Display User Message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Get and Display Assistant Response
        try:
            with st.spinner("Analyzing your query..."):
                response = get_chat_response(client, st.session_state.messages, selected_language)
                
            with st.chat_message("assistant"):
                st.markdown(response)
                
            st.session_state.messages.append({"role": "assistant", "content": response})
        except RuntimeError as e:
            st.error(str(e))

if __name__ == "__main__":
    main()
