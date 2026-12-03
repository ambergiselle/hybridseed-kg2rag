"""Dense encoders of the seed retrieval: mxbai-embed-large-v1, MedCPT and all-MiniLM-L6-v2.

mxbai and MiniLM use llama_index's HuggingFaceEmbedding (the loader of the original KG2RAG pipeline): passages with
get_text_embedding_batch, queries with get_query_embedding (normalised, so the dot product is the cosine). MedCPT uses
its query encoder for questions (max 64 tokens) and its article encoder for passages (title "", max 512 tokens); the
[CLS] vector, not normalised. Corpus embeddings are cached once (``preprocess/encode_corpus.py``) and searched with a
matrix-vector product.
"""

import numpy as np

EMB = {"mxbai": "mixedbread-ai/mxbai-embed-large-v1", "minilm": "sentence-transformers/all-MiniLM-L6-v2",
       "medcpt": "ncbi/MedCPT-Query-Encoder + ncbi/MedCPT-Article-Encoder"}
ENC_NAME = {"mxbai": "mxbai-embed-large-v1", "medcpt": "MedCPT", "minilm": "MiniLM"}
PASSAGE_BATCH = {"mxbai": 16, "minilm": 64, "medcpt": 64}  # corpus encoding batch sizes of the cached embeddings


class HFEnc:
    """mxbai / MiniLM through llama_index's HuggingFaceEmbedding."""

    def __init__(self, e, device="cuda"):
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding

        self.m = HuggingFaceEmbedding(model_name=EMB[e], device=device, embed_batch_size=PASSAGE_BATCH[e])

    def q(self, texts):
        return np.asarray([self.m.get_query_embedding(t) for t in texts], dtype=np.float32)

    def p(self, texts):
        return np.asarray(self.m.get_text_embedding_batch(texts, show_progress=False), dtype=np.float32)

    def params(self):
        return sum(p.numel() for p in self.m._model.parameters())


class MedCPT:
    """MedCPT query encoder (questions) and, with articles=True, article encoder (passages)."""

    def __init__(self, device="cuda", articles=False):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.t, self.device = torch, device
        self.qt = AutoTokenizer.from_pretrained("ncbi/MedCPT-Query-Encoder")
        self.qm = AutoModel.from_pretrained("ncbi/MedCPT-Query-Encoder").to(device).eval()
        if articles:
            self.at = AutoTokenizer.from_pretrained("ncbi/MedCPT-Article-Encoder")
            self.am = AutoModel.from_pretrained("ncbi/MedCPT-Article-Encoder").to(device).eval()

    def _run(self, tok, mdl, batch, **kw):
        with self.t.no_grad():
            enc = tok(*batch, truncation=True, padding=True, return_tensors="pt", **kw).to(self.device)
            return mdl(**enc).last_hidden_state[:, 0, :].float().cpu().numpy()

    def q(self, texts, bs=64):
        return np.concatenate([self._run(self.qt, self.qm, ([*texts[i:i + bs]],), max_length=64) for i in range(0, len(texts), bs)])

    def p(self, texts, bs=PASSAGE_BATCH["medcpt"]):
        return np.concatenate([self._run(self.at, self.am, ([["", x] for x in texts[i:i + bs]],), max_length=512)
                               for i in range(0, len(texts), bs)])

    def params(self):
        return sum(p.numel() for m in (self.qm, getattr(self, "am", None)) if m is not None for p in m.parameters())


def encoder(e, device="cuda", articles=False):
    return MedCPT(device, articles=articles) if e == "medcpt" else HFEnc(e, device)


def encode_queries(texts, encoders=("mxbai", "medcpt", "minilm"), device="cuda"):
    """{encoder: query matrix}, one encoder loaded at a time. MedCPT encodes in batches of 64 (as in the thesis run)."""
    import gc

    Q = {}
    for e in encoders:
        enc = encoder(e, device)
        Q[e] = enc.q(list(texts))
        del enc
        gc.collect()
        if device == "cuda":
            import torch
            torch.cuda.empty_cache()
    return Q
