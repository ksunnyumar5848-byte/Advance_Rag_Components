
import sys
import os
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag_utils import Load_Documnet, split_documents,create_faisse_store
from config import TOP_K
from llm_client import chat , get_chat_model

def hypothitical_message(query:str):
    """
      it resived the user Queary and send into the llm , llm are send the response the 
      but i set the llm respons the behavier do not genrate the chatly message 
    """
    prompt=f"""
        Write a short support-article passage that answers the question.
        Use the vocabulary of a technical knowledge base.
        Do not say that the passage is hypothetical.
        Stay under 120 words.
        Question:{query}
        """
    return chat(prompt)