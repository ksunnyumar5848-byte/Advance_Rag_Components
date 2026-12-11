import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from llm_client import chat
from rag_utils import create_faisse_store,Load_Documnet,split_documents,Document_label, print_banner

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