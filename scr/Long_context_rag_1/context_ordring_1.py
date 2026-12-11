import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from llm_client import chat ,CHAT_MODEL
from rag_utils import create_faisse_store,Load_Documnet,split_documents,Document_label, print_banner
from config import LONG_CONTEXT_TOP_K

def order_for_longcontext(document:str):
    """
     documents must already be ordered from most relevant to least relevant.
        Even positions fill the front. Odd positions fill the back, then the back
        is reversed so the second best passage lands at the end.
    """
    front=[]
    back=[]

    for chunk , index in enumerate(document):
        if index%2==0:
            front.append(chunk)
        else:
            back.append(chunk)
    back.reverse()
    return front+back

def main():
    print_banner("Context ordring ans ")
    print(f"chat model : {CHAT_MODEL}")

    question = (
            "What was Northwind Q4 2024 revenue, how many annual leave days does the "
            "2024 policy allow, and what is the domestic hotel cap?")
    print(f"Question: {question}")
    print(
            "A long prompt can bury a useful passage in the middle. "
            "This script moves high-ranked passages to the start and the end." )

    chunks=split_documents(Load_Documnet())
    store=create_faisse_store(chunks)

    found=store.similarity_search_with_score(question,k=LONG_CONTEXT_TOP_K)

    relevence_order=[document for document , score in found]

    print_banner("Relevance order from FAISS")
    print("Position 1 is the closest passage. Lower distance is closer.")

