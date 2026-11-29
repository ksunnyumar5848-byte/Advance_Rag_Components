import sys
import os
from pathlib import Path
PROJECT_ROOT =Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT)) 

from llm_client import chat
from config import CANDIDATE_K ,CHAT_MODEL
from rag_utils import (
    count_token,
    load_faiss_store,
    Load_Documnet,
    print_banner,
    split_documents
)

def extract_relevent_chunks(question:str,passege:str)->str:
    """
     copy a helpful string and return the empty string 
    """
    prompt=f"""
            
       question: {question}
        
     passege:{passege}

   copy only the sentance form the passege that help the answer the question 
   Do not add facts that are not in the passage.
   If nothing helps, return the single word NONE.
       
"""
    extracted=chat(prompt).strip()
    if extracted.upper()=="NONE":
        return ""
    return extracted

