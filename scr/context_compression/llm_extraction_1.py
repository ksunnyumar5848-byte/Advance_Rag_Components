import sys
import os
from pathlib import Path
PROJECT_ROOT =Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT)) 

from config import CANDIDATE_K ,CHAT_MODEL
from rag_utils import (
    count_token,
    load_faiss_store,
    Load_Documnet,
    print_banner,
    split_documents
)

