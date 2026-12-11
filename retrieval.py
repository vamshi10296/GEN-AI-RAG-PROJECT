"""Dense top-3 baseline and keyword+dense reciprocal rank fusion."""
from collections import defaultdict
from dataclasses import dataclass
import re
from rank_bm25 import BM25Okapi

K = 3
POOL = 10
RRF_K = 60


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


@dataclass(frozen=True)
class Passage:
    id: str
    page: int
    text: str


@dataclass
class Ranking:
    passages: list
    dense: list
    lexical: list
    fused: dict


class Retriever:
    def __init__(self, collection, encoder):
        self.collection = collection
        self.encoder = encoder
        records = collection.get(include=["documents", "metadatas"])
        self.corpus = {cid: Passage(cid, meta["page"], text)
                       for cid, text, meta in zip(records["ids"], records["documents"], records["metadatas"])}
        self.ids = sorted(self.corpus)
        self.bm25 = BM25Okapi([tokens(self.corpus[cid].text) for cid in self.ids])

    def search(self, question, mode):
        if not question.strip():
            raise ValueError("Enter a question.")
        vector = self.encoder.encode(question, normalize_embeddings=True, show_progress_bar=False)
        depth = K if mode == "dense" else POOL
        result = self.collection.query(query_embeddings=[vector.tolist()],
                                       n_results=min(depth, len(self.ids)), include=["distances"])
        dense = list(zip(result["ids"][0], [1-d for d in result["distances"][0]]))
        if mode == "dense":
            return Ranking([self.corpus[c] for c, _ in dense], dense, [], {})
        if mode != "hybrid":
            raise ValueError(f"Unknown retrieval mode: {mode}")
        scores = self.bm25.get_scores(tokens(question))
        lexical = sorted(((cid, float(score)) for cid, score in zip(self.ids, scores) if score > 0),
                         key=lambda entry: (-entry[1], entry[0]))[:POOL]
        fused = defaultdict(float)
        for ranking in [dense, lexical]:
            for rank, (cid, _) in enumerate(ranking, 1):
                fused[cid] += 1 / (RRF_K + rank)
        best = sorted(fused, key=lambda cid: (-fused[cid], cid))[:K]
        return Ranking([self.corpus[cid] for cid in best], dense, lexical, dict(fused))


def print_ranking(result):
    for label, ranking in [("BM25", result.lexical), ("Dense", result.dense)]:
        print(f"{label} top 3:", ", ".join(f"{cid} ({score:.3f})" for cid, score in ranking[:3]) or "no match")
    for rank, item in enumerate(result.passages, 1):
        print(f"  {rank}. {item.id} | page {item.page} | RRF {result.fused[item.id]:.5f} | {item.text[:72]}")
