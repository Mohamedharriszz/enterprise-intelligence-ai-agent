
import re
import numpy as np
import faiss

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder


class PDFHybridRetriever:

    def __init__(
        self,
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        reranker_model="cross-encoder/ms-marco-MiniLM-L-6-v2"
    ):

        self.embedding_model_name = embedding_model
        self.reranker_model_name = reranker_model

        self.encoder = None
        self.reranker = None

        self.index = None
        self.bm25 = None

        self.chunks = []
        self.tokenized_chunks = []

        self.ready = False

    @staticmethod
    def tokenize(text):
        return re.findall(r"[a-zA-Z0-9]+", text.lower())

    def load_models(self):

        if self.encoder is None:
            self.encoder = SentenceTransformer(
                self.embedding_model_name
            )

        if self.reranker is None:
            self.reranker = CrossEncoder(
                self.reranker_model_name
            )

    def build_index(self, chunks):

        if not chunks:
            raise ValueError("No PDF chunks provided.")

        self.load_models()

        self.chunks = []

        for index, chunk in enumerate(chunks):

            text = str(chunk.get("text", "")).strip()

            if not text:
                continue

            self.chunks.append({
                "chunk_id": chunk.get("chunk_id", index + 1),
                "page": chunk.get("page", None),
                "text": text,
                "characters": len(text)
            })

        if not self.chunks:
            raise ValueError("No usable text chunks found.")

        # BM25 keyword index
        self.tokenized_chunks = [
            self.tokenize(chunk["text"])
            for chunk in self.chunks
        ]

        self.bm25 = BM25Okapi(self.tokenized_chunks)

        # FAISS semantic index
        texts = [chunk["text"] for chunk in self.chunks]

        embeddings = self.encoder.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True
        )

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32
        )

        dimension = embeddings.shape[1]

        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)

        self.ready = True

        return {
            "total_chunks": len(self.chunks),
            "embedding_dimension": dimension,
            "faiss_vectors": self.index.ntotal,
            "bm25_documents": len(self.tokenized_chunks)
        }

    def search(
        self,
        query,
        top_k=5,
        candidate_k=10,
        semantic_weight=0.5
    ):

        if not self.ready:
            raise RuntimeError("Build the PDF index first.")

        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if not 0 <= semantic_weight <= 1:
            raise ValueError("semantic_weight must be between 0 and 1.")

        candidate_k = min(
            max(candidate_k, top_k),
            len(self.chunks)
        )

        top_k = min(top_k, len(self.chunks))

        # ----------------------------------------
        # A. FAISS semantic search
        # ----------------------------------------

        query_embedding = self.encoder.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32
        )

        semantic_scores, semantic_ids = self.index.search(
            query_embedding,
            candidate_k
        )

        semantic_results = {}

        for score, idx in zip(
            semantic_scores[0],
            semantic_ids[0]
        ):
            if idx >= 0:
                semantic_results[int(idx)] = float(score)

        # ----------------------------------------
        # B. BM25 keyword search
        # ----------------------------------------

        query_tokens = self.tokenize(query)

        keyword_scores = self.bm25.get_scores(query_tokens)

        keyword_ids = np.argsort(keyword_scores)[::-1][
            :candidate_k
        ]

        keyword_results = {
            int(idx): float(keyword_scores[idx])
            for idx in keyword_ids
            if keyword_scores[idx] > 0
        }

        # ----------------------------------------
        # C. Combine candidate results
        # ----------------------------------------

        candidate_ids = list(
            set(semantic_results) | set(keyword_results)
        )

        if not candidate_ids:
            return []

        # Normalize scores for hybrid ranking
        max_semantic = max(
            semantic_results.values(), default=1.0
        )

        max_keyword = max(
            keyword_results.values(), default=1.0
        )

        pairs = []
        metadata = []

        for idx in candidate_ids:

            semantic_score = (
                semantic_results.get(idx, 0.0)
                / max(abs(max_semantic), 1e-8)
            )

            keyword_score = (
                keyword_results.get(idx, 0.0)
                / max(abs(max_keyword), 1e-8)
            )

            hybrid_score = (
                semantic_weight * semantic_score
                + (1 - semantic_weight) * keyword_score
            )

            pairs.append((query, self.chunks[idx]["text"]))

            metadata.append({
                "index": idx,
                "semantic_score": semantic_score,
                "keyword_score": keyword_score,
                "hybrid_score": hybrid_score
            })

        # ----------------------------------------
        # D. Cross-Encoder reranking
        # ----------------------------------------

        rerank_scores = self.reranker.predict(
            pairs,
            show_progress_bar=False
        )

        results = []

        for meta, rerank_score in zip(
            metadata,
            rerank_scores
        ):

            chunk = self.chunks[meta["index"]]

            results.append({
                "chunk_id": chunk["chunk_id"],
                "page": chunk["page"],
                "text": chunk["text"],
                "semantic_score": round(
                    meta["semantic_score"], 4
                ),
                "keyword_score": round(
                    meta["keyword_score"], 4
                ),
                "hybrid_score": round(
                    meta["hybrid_score"], 4
                ),
                "rerank_score": float(rerank_score)
            })

        results.sort(
            key=lambda item: item["rerank_score"],
            reverse=True
        )

        return results[:top_k]
