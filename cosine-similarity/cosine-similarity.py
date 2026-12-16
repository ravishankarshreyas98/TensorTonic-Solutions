import numpy as np

def cosine_similarity(a: list, b: list) -> float:
    """
    Returns the cosine similarity as a Python float.
    """
    # Write code here
    ai_square = 0
    bi_square = 0
    dotp = 0
    for ai,bi in zip(a,b):
        ai_square += ai*ai
        bi_square += bi*bi
        dotp += ai*bi

    if dotp == 0:
        return 0
    return dotp/(pow(bi_square,0.5)*pow(ai_square,0.5));