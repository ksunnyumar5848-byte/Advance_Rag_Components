"""
  denise retrival mai simple simintic Search hota hai yaha per mere Queary vector db mai 
  retrive hota hai then mere ko similarities mai basics per chunk milta hai 
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))