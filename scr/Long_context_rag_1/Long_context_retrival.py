import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag_utils import Load_Documnet,create_faisse_store,print_banner,Document_label,split_documents,count_token
from config import LONG_CONTEXT_TOP_K,CHAT_MODEL
from llm_client import chat 


