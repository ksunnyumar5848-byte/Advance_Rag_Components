import sys
import os
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
import re
from config import RRF_K ,TOP_K
from rag_utils import create_faisse_store ,display_documents,Load_Documnet,split_documents,print_banner
from langchain_community.retrievers import BM25Retriever


LIST_SIZE=5

def tokenizer(text:str)->list[str]:
    """
      this methods are the accepts the text and convet into the token number 

    """
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())



