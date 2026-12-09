import re
from pathlib import Path
import sys
import os
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from langchain_community.retrievers import BM25Retriever
from rag_utils import  Load_Documnet,  print_banner,display_documents,split_documents
from config import TOP_K

def tokenize(text: str) -> list[str]:
    """Lowercase the text and keep error codes such as AUTH-401 as one token. this are text and 
       error code are convert into the text 
    """
    # Extract lowercase words, numbers, and hyphenated terms such as AUTH-401 as single tokens.
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower())

def main():
    print_banner("Sparse Retrival Concept")
    query="AUTH-401"
    print(f"User query: {query}")
    print(
            "AUTH-401 is a rare exact code. BM25 should rank the troubleshooting "
            "article above passages that only talk about sign-in in general words."
        )
    print("This script does not call the Gemini api llm .")

    chunks=split_documents(Load_Documnet())
    retriver=BM25Retriever.from_documents(chunks,preprocess_func=tokenize)
    retriver.k=TOP_K
    ranked=retriver.invoke(query)
    all_score=retriver.vectorizer.get_scores(tokenize(query))

    score_for_documents={
        id(document):float(score)
        for document ,score in  zip(retriver.docs,all_score)
    }
    scores = [
    round(score_for_documents[id(document)], 4)
    for document in ranked
]

    display_documents(
    ranked,
    scores,
    score_label="BM25 score (higher is better)",
    heading="BM25 results"
    )
if __name__=="__main__":
    main()
