import sys
from pathlib import Path

import numpy as np

from corpus import digest, read
from features import embeddings

if __name__ == "__main__":
    source, texts, *_ = read(sys.argv[1])
    out = Path("private")
    out.mkdir(mode=0o700, exist_ok=True)
    full, local = embeddings(source, sum(texts, []), Path(".models"))
    np.savez(out / "e5.npz", full=full, local=local, digest=digest([source, texts]))
    print(full.shape, local.shape)
