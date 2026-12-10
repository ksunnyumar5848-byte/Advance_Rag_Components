
import sys
import os
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag_utils import Load_Documnet, split_documents,create_faisse_store,print_banner,display_documents
from config import TOP_K,CHAT_MODEL
from llm_client import chat , get_embedding_model

def hypothitical_message(query:str):
    """
      it resived the user Queary and send into the llm , llm are send the response the 
      but i set the llm respons the behavier do not genrate the chatly message 
    """
    prompt=f"""
        Write a short support-article passage that answers the question.
        Use the vocabulary of a technical knowledge base.
        Do not say that the passage is hypothetical.
        Stay under 120 words.
        Question:{query}
        """
    return chat(prompt)

def main():
    print_banner("Hyde Retrival ")
    print(f"Model name: {CHAT_MODEL}")
    query="People say they get kicked out of Atlas after a while and have to sign in again. What should the app do?"
    print(f"user Query : {query}")

    print(
            "The troubleshooting guide already says the app 'kicked them out' and maps that "
            "complaint to AUTH-401. The refresh endpoint is in a nearby section. HyDE embeds "
            "a model-written support passage and searches with that vector instead of the "
            "short question. Compare the two ranked lists."
        )
    hypothitical=hypothitical_message(query)
    print_banner("Hypothitical Message")
    print(hypothitical)

    chunks=split_documents(Load_Documnet())
    store=create_faisse_store(chunks)
    direct=store.similarity_search_with_score(query,k=TOP_K)
    display_documents(
        [ document for document , score in direct],
        [score for document , score in direct],
        score_label="FAISS distance (lower is closer)",
        heading="Search with user Query "
    )

    embedding=get_embedding_model()
    vector=embedding.embed_query(hypothitical)
    hyde_found=store.similarity_search_with_score(vector,k=TOP_K)

    display_documents(
        [document for document ,score in hyde_found],
        [score for document , score in hyde_found],
         score_label="FAISS distance (lower is closer)",
        heading="Search with the hypothetical passage",
    )
    print(
            "\nThe second list is ranked against the hypothetical passage, not against "
            "the short user question. Passages written in the same style move up."
        )
    
if __name__=="__main__":
    main()


    
            