"""Stable exact BGE/CLAP ordering and rank fusion."""

def require(condition,message):
    if not condition: raise ValueError(message)


def orders(vectors, matrices):
    import numpy as np

    ranked = {}
    for name, query in vectors.items():
        values = np.einsum("ij,j->i", matrices[name], query)
        require(np.isfinite(values).all() and np.max(np.abs(values)) <= 1.00000001, f"{name}余弦超界")
        ranked[name] = np.argsort(-values, kind="stable")
    return ranked


def rrf(bge, clap, weight):
    import numpy as np

    br, cr = np.empty(len(bge), dtype=np.float64), np.empty(len(clap), dtype=np.float64)
    br[bge] = cr[clap] = np.arange(1, len(bge) + 1)
    scores = weight / (60 + br) + (1 - weight) / (60 + cr)
    return np.argsort(-scores, kind="stable")
