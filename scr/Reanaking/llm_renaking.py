import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import CHAT_MODEL,TOP_K,CANDIDATE_K
from rag_utils import create_faisse_store,Load_Documnet,split_documents,print_banner,display_documents
from llm_client import chat

def score_condidate(quary:str,documents):
    """
    
    """
    Numbered=[]

    for index ,document in enumerate(documents):
        Numbered.append(f" passage {index}: \n {document.page_content}")
    prompt = f"""Score each passage from 0 to 10 for how well it answers the question.
    10 means the passage states the answer. 0 means it does not help.
    Return one line per passage and nothing else, in this format:
    index | score | short reason


Question:{quary}
{chr(10).join(Numbered)}

    """
    scores = [0.0 for _document in documents]
    reasons = ["not scored" for _document in documents]
    for line in chat(prompt).splitlines():
            parts = [part.strip() for part in line.split("|")]
            if len(parts) < 2:
                continue
            index_text = parts[0].lower().replace("passage", "").strip()
            if not index_text.isdigit():
                continue
            index = int(index_text) - 1
            if not 0 <= index < len(documents):
                continue
            try:
                scores[index] = float(parts[1])
            except ValueError:
                continue
            reasons[index] = parts[2] if len(parts) > 2 else ""
    return list(zip(scores, reasons))

def main() -> None:
    print_banner("LLM reranking")
    print(f"Chat model: {CHAT_MODEL}")
    query = "What is the API rate limit on the Growth plan?"
    print(f"User query: {query}")

    chunks = split_documents(Load_Documnet)
    store = create_faisse_store(chunks)
    found = store.similarity_search_with_score(query, k=CANDIDATE_K)
    candidates = [document for document, _score in found]
    distances = [round(float(score), 4) for _document, score in found]
    display_documents(
        candidates,
        distances,
        score_label="FAISS distance (lower is closer)",
        heading="Order before reranking",
    )

    judged = score_condidate(query, candidates)
    print_banner("Scores from the chat model")
    for index, (score, reason) in enumerate(judged, start=1):
        print(f"Passage {index}: {score} | {reason}")

    order = sorted(range(len(candidates)), key=lambda index: judged[index][0], reverse=True)
    reranked = [candidates[index] for index in order]
    scores = [judged[index][0] for index in order]
    display_documents(
        reranked[:TOP_K],
        scores[:TOP_K],
        score_label="LLM relevance (higher is better)",
        heading=f"Order after reranking, top {TOP_K}",
    )


if __name__ == "__main__":
    main()
