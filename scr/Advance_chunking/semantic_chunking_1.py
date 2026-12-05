import sys
from pathlib import Path

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from config import CHUNK_SIZE, CHUNK_OVERLAP,SIMILARITY_BREAKPOINT_PERCENTILE
from rag_utils import count_token, Load_Documnet, print_banner
from llm_client import get_embedding_model


def splict_sentance(text:str):
    import re

    normalized=text.replace("\n"," ")
    pieces = re.split(r"(?<=[.!?])\s+", normalized)

    return [piece.strip() for piece in pieces if len(piece.strip()) > 40]

def consion_simalarity(left,right):
    """
    this methods are the accept two vectors 
    and simality based chunking 
    here left and rigth are the two vectors 
    calculate the magnitued the vectors 

    Calculate how similar two vectors are based on the angle between them.
    
        Returns:
            1.0  -> Vectors point in exactly the same direction.
            0.0  -> Vectors are perpendicular or one of them is empty.
           -1.0  -> Vectors point in exactly opposite directions.
    
        Example:
            left  = [1, 0] & right = [1, 0]
            Output = 1.0
    
            left  = [1, 0] & right = [0, 1]
            Output = 0.0
    """

    left_vector=np.asarray(left,dtype=float)
    right_vector=np.asarray(right,dtype=float)

    denominator=float(np.linalg.norm(left_vector)*np.linalg.norm(right_vector))

    if denominator==0:
        return 0.0
    return float(np.dot(left_vector, right_vector) / denominator)

def semantic_chunk(sentences:list[str],embeddings):
    """
    Group sentences into chunks based on semantic similarity.
    
        Returns:
            chunks: Groups of sentences that are semantically related.
            threshold: The similarity score used to decide where to split.
    
        Example:
            Sentences discussing the same topic stay together.
            A sentence with a significant topic change may start a new chunk

    """
    vector=embeddings.embed_document(sentences)

    similarities=[
        consion_simalarity(vector[index],vector[index+1])
        for index in range(len(vector)-1)
    ]

    threshold = float(np.percentile(similarities, SIMILARITY_BREAKPOINT_PERCENTILE))
    
    print_banner("Similarity between neighboring sentences")
    print(
            f"A new chunk starts when similarity is at or below the "
            f"{SIMILARITY_BREAKPOINT_PERCENTILE}th percentile ({threshold:.3f})."
    )

    for index, similarity in enumerate(similarities):
        marker = "  BREAK" if similarity <= threshold else ""
        preview = sentences[index + 1][:70]  # Display only the first 70 characters.
        print(f"{index:02d} -> {index + 1:02d}  {similarity:.3f}{marker}  {preview}")
    
        # Start the first chunk with the first sentence.
        groups: list[list[str]] = [[sentences[0]]]
    
        # Decide whether each next sentence belongs to the current chunk or starts a new one.
        for index, similarity in enumerate(similarities):
            if similarity <= threshold:
                groups.append([sentences[index + 1]])  # Start a new chunk at a topic boundary.
            else:
                groups[-1].append(sentences[index + 1])  # Add to the current chunk.
    
        # Join the sentences within each group into a single text chunk.
        chunks = [" ".join(group) for group in groups]
        return chunks, threshold

    


    


