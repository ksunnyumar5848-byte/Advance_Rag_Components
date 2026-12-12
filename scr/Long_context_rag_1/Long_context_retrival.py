import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag_utils import Load_Documnet,create_faisse_store,print_banner,Document_label,split_documents,count_token
from config import LONG_CONTEXT_TOP_K,CHAT_MODEL,TOKEN_BUDGET
from llm_client import chat 

def select_within_bugget(documents)->tuple[list,list]:
    """
     store the best message and if bugget token are less then not store 
    """
    selected=[]
    used_token=0 
    droped=[]

    for document in documents:
        token=count_token(documents.page_content())
        if used_token+token>TOKEN_BUDGET:
            droped.append(document,token)
            continue
        
        selected.append(document)
        used_token+=token
    return selected ,droped

def main():
    print_banner("Long context retrival")
    print(f"chat model : {CHAT_MODEL}")
    print(f"Token Budget:{TOKEN_BUDGET}")
    question = (
            "What was Northwind Q4 2024 revenue, how many annual leave days does the "
            "2024 policy allow, and what is the domestic hotel cap?"
        )
    print(f"Question: {question}")

    chunks=split_documents(Load_Documnet())
    store=create_faisse_store(chunks)
    found=store.similarity_search_with_score(question,k=LONG_CONTEXT_TOP_K)

    
    



