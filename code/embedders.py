"""Seed embedders of the final configurations.

  mxbai   mixedbread-ai/mxbai-embed-large-v1 (KG2RAG's embedder) via the pipeline's loader
          (llama_index HuggingFaceEmbedding as kg_rag_distractor.init_models: no query instruction, normalised, cosine)
  minilm  sentence-transformers/all-MiniLM-L6-v2, same loader (max_seq_length 256 from the model)
  medcpt  ncbi/MedCPT-Query-Encoder (questions, max_length 64) / ncbi/MedCPT-Article-Encoder (passages as
          [title, text] with an empty title, max_length 512), [CLS] embeddings, inner product (model-card usage)

``encoder(e)`` returns an object with ``q(texts)`` (query vectors) and ``p(texts)`` (passage vectors) as float32
arrays. The open-corpus matrices are cached by tools/build_open_corpus.py (mxbai: output/bioasq/open/corpus_emb.npy;
MiniLM / MedCPT: output/bioasq/embedders/cache/open_{minilm,medcpt}.npy).
"""

import numpy as np

EMB = {"mxbai": "mixedbread-ai/mxbai-embed-large-v1", "minilm": "sentence-transformers/all-MiniLM-L6-v2",
       "medcpt": "ncbi/MedCPT-Query-Encoder + ncbi/MedCPT-Article-Encoder"}


class HFEnc:
    """The pipeline's own loader (kg_rag_distractor.init_models)."""

    def __init__(self, name, bs, device="cuda"):
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding
        self.m = HuggingFaceEmbedding(model_name=name, device=device, **({"embed_batch_size": bs} if bs else {}))

    def q(self, texts):
        return np.asarray([self.m.get_query_embedding(t) for t in texts], dtype=np.float32)

    def p(self, texts):
        return np.asarray(self.m.get_text_embedding_batch(texts, show_progress=False), dtype=np.float32)


class MedCPT:
    def __init__(self, device="cuda"):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.t, self.device = torch, device
        self.qt, self.qm = AutoTokenizer.from_pretrained("ncbi/MedCPT-Query-Encoder"), AutoModel.from_pretrained("ncbi/MedCPT-Query-Encoder").to(device).eval()
        self.at, self.am = AutoTokenizer.from_pretrained("ncbi/MedCPT-Article-Encoder"), AutoModel.from_pretrained("ncbi/MedCPT-Article-Encoder").to(device).eval()

    def _run(self, tok, mdl, batch, **kw):
        with self.t.no_grad():
            enc = tok(*batch, truncation=True, padding=True, return_tensors="pt", **kw).to(self.device)
            return mdl(**enc).last_hidden_state[:, 0, :].float().cpu().numpy()

    def q(self, texts, bs=64):
        return np.concatenate([self._run(self.qt, self.qm, ([*texts[i:i + bs]],), max_length=64) for i in range(0, len(texts), bs)])

    def p(self, texts, bs=64):
        return np.concatenate([self._run(self.at, self.am, ([["", x] for x in texts[i:i + bs]],), max_length=512)
                               for i in range(0, len(texts), bs)])


def encoder(e, device="cuda"):
    if e == "medcpt":
        return MedCPT(device)
    return HFEnc(EMB[e], None if e == "mxbai" else 64, device)  # open corpus batch; Setting B uses the pipeline's VectorStoreIndex path
