"""
  denise retrival mai simple simintic Search hota hai yaha per mere Queary vector db mai 
  retrive hota hai then mere ko similarities mai basics per chunk milta hai 
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag_utils import load_faiss_store, Load_Documnet,count_token,print_banner,split_documents,create_faisse_store
from config import TOP_K,CHUNK_OVERLAP

def main():
    """
    you queary and seach in the vector then simintick response 
    """
    print_banner("Dense retrieval")
    query = "How can a customer get their money back if Atlas CRM is not a fit?"
    print(f"User query: {query}")
    print(
            "The query says 'money back' and 'not a fit'. "
            "The source documents say 'refund' and 'reverse the first invoice'. "
            "Dense search can connect those different words."
    )

    chunks=split_documents(Load_Documnet())
    store=create_faisse_store(chunks)
    found=store.similarity_search_with_score(query,TOP_K)
    
