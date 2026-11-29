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
    split_documents,
    create_faisse_store,
    display_documents,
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

def main():
    print_banner(" Topic context compression ")
    print(f"Chat modal : {CHAT_MODEL}")

    question=("What monthly premium does an employee pay for employee-only coverage "
            "on the Northstar Health PPO?")

    print(f"Question :{question}")

    chunks=split_documents(Load_Documnet)
    store=create_faisse_store(chunks)
    found=store.similarity_search_with_score(question,k=CANDIDATE_K)
    documents = [document for document, _score in found]
    distances = [round(float(score), 4) for _document, score in found]
    display_documents(
            documents,
            distances,
            score_label="FAISS distance (lower is closer)",
            heading="Passages before extraction",
    )
    original_text= "\n\n".join(document.page_content for document in documents)

    extracts = []
    print_banner("Extraction from each passage")

    for index ,document in enumerate(documents,start=1):
        extracted=extract_relevent_chunks(question,document.page_content)
        before=count_token(document.page_content)
        after=count_token(extracted)

        print(f"\nPassage {index}: {before} tokens before, {after} tokens after")
        print(extracted or "(nothing kept)")

        if extracted:
            extracts.append(extracted)
        compressed = "\n\n".join(extracts)
        print_banner("Token comparison")
        print(f"Tokens in retrieved passages: {count_token(original_text)}")
        print(f"Tokens in extracted evidence: {count_token(compressed)}")
        print("The answer step below sees only the extracted evidence.")

    answer = chat(
                "Answer the question in two or three sentences using only the evidence.\n\n"
                f"Question: {question}\n\nEvidence:\n{compressed}"
            )
    print_banner("Answer from compressed context")
    print(answer)

           
        
        
if __name__ == "__main__":
     main()
        



    

