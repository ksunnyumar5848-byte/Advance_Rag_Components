import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag_utils import create_faisse_store,Load_Documnet,split_documents,print_banner,display_documents
from config import TOP_K

def search(store,quary:str,metadata_filtering,featch_k:int,Heading:str):
    """
    this methods are filter the user question acording the mete data filtring 
    and simantic search it give the top k 
    """

    if metadata_filtering is None:
        filter_discription=None
    elif callable(metadata_filtering):
        filter_discription=metadata_filtering.__doc__
    else:
        filter_discription=str(metadata_filtering)

    print_banner(Heading)
    print(f"filter_discription : {filter_discription}")

    found=store.similarity_search_with_score(
        quary,
        k=TOP_K,
        filter=metadata_filtering,
        featch_k=featch_k
    )
    if not found:
        print("No passages matched both the query and the filter.")
        return
    
        # Display the retrieved documents along with their similarity distances.
    display_documents(
        [document for document, score in found],
        [round(float(score),4) for document ,score in found],
        score_label="FAISS distance (lower is closer)",
        heading="Matching passages",
    )
    
def support_articles_from_2025(metadata: dict) -> bool:
    """department is Customer Support and year is 2025."""
    return (
        metadata.get("department") == "Customer Support"
        and metadata.get("year") == "2025"
    )
    
    

    
