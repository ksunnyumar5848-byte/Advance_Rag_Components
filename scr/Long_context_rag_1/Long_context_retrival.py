import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag_utils import Load_Documnet,create_faisse_store,print_banner,Document_label,split_documents,count_token
from config import LONG_CONTEXT_TOP_K,CHAT_MODEL,TOKEN_BUDGET
from llm_client import chat 

def select_within_budget(documents)->tuple[list,list]:
    """
     store the best message and if bugget token are less then not store 
    """
    selected=[]
    used_token=0 
    dropped=[]

    for document in documents:
        token=count_token(documents.page_content())
        if used_token+token>TOKEN_BUDGET:
            dropped.append(document,token)
            continue
        
        selected.append(document)
        used_token+=token
    return selected ,dropped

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
    corpus_tokens=sum(count_token(chunk.page_content) for chunk in chunks)

    retrieved=[document for document , score in found]
    print_banner("Retrieved passages before the budget")
    print(f"Chunks in the full knowledge base: {len(chunks)} ({corpus_tokens} tokens)")
    print(f"Chunks retrieved: {len(retrieved)}")

    for index, (document,score) in enumerate(found):
        token=count_token(document.page_content)
        print(f"index : {index}  {Document_label(document.page_content)} | total_token: {token} , | distance :{float(score)*4} ")

    selected, dropped = select_within_budget(retrieved)
    selected_tokens = sum(count_token(document.page_content) for document in selected)
    print_banner("After the token budget")
    print(f"Kept {len(selected)} passages and {selected_tokens} tokens.")
    print(f"Full corpus tokens that were not sent: {corpus_tokens - selected_tokens}")

    if dropped:
        print("droped because they did not fit ")
        for document , token in dropped:
            print(f"document : {Document_label(document.page_content)} token : {token}")
    else:
        print("fill every thing in the budget ")
    context = "\n\n".join(
            f"[{Document_label(document)}]\n{document.page_content.strip()}"
            for document in selected
        )
    answer = chat(
            "Answer the question in a few sentences using only the context. "
            "If a fact is missing, say so.\n\n"
            f"Question: {question}\n\nContext:\n{context}"
        )
    print_banner("Answer from the budgeted context")
    print(answer)
    
    
    if __name__ == "__main__":
        main()
    

    
    



