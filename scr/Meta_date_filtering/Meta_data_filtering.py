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

def main() -> None:
    print_banner("Metadata filtering")
    print(
        "Distances are computed first, then metadata drops passages. "
        "fetch_k must be large enough to see matching passages after that drop."
    )
    leave_query = "How many paid annual leave days does a full-time employee receive?"
    support_query = "What does error AUTH-401 mean?"
    print(f"Leave query: {leave_query}")
    print(f"Support query: {support_query}")

    chunks = split_documents(Load_Documnet())
    store = create_faisse_store(chunks)
    fetch_k = len(chunks)

    search(store, leave_query, None, fetch_k, "Example 1: no metadata filter")
    search(
        store,
        leave_query,
        {"year": "2023"},
        fetch_k,
        "Example 2: one condition, year 2023",
    )
    search(
        store,
        leave_query,
        {"department": "Human Resources", "year": "2024"},
        fetch_k,
        "Example 3: two conditions, Human Resources and year 2024",
    )
    search(
        store,
        support_query,
        support_articles_from_2025,
        fetch_k,
        "Example 4: a function filter for Customer Support in 2025",
    )


if __name__ == "__main__":
    main()

    
    

    
