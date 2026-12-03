"""KG2RAG on BioASQ factoid questions with open-retrieval seeds (KG2RAG mode, entity+siblings expansion).

Per question, given its candidate pool (the shared pool of the 7 configurations) and one configuration's 10 seeds:
    1. Seeds: the configuration's top-10 corpus passages with their seed scores (retrievers.py)
    2. KG expansion (entity+siblings): unretrieved sibling chunks of the highly related seed documents (KG2RAG's own
       step), plus pool chunks that share a normalised KG-64 triplet entity with a seed
    3. Graph filter: KG2RAG's maximum-spanning-tree filter, candidate contexts ranked by bge-reranker-large
    4. Context ordering (chunks of the same document together)
    5. Overflow fallback: if the context does not fit one reader prompt, drop the lowest-reranked chunk(s) (logged)
    6. Answer: Llama-3.1-8B-Instruct served by vLLM (temperature 0, 256 tokens), up to 5 ranked entities + justification

The results are deterministic only with PYTHONHASHSEED=0 (the KG steps iterate over Python sets and dicts).
"""

import logging
import os
from typing import Any

import openai
import ujson as json
from llama_index.core import PromptTemplate, Settings
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.prompts.prompt_utils import get_biggest_prompt
from llama_index.core.response_synthesizers import ResponseMode
from llama_index.core.schema import MetadataMode, QueryBundle, TextNode
from llama_index.llms.openai_like import OpenAILike
from tqdm import tqdm

from retrievers import TOP_K, seed_nodes
from util.kg_post_processor import GraphFilterPostProcessor, KGRetrievePostProcessor, NaivePostprocessor
from util.kg_response_synthesizer import get_response_synthesizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("KG2RAG")
logging.getLogger("httpx").setLevel(logging.CRITICAL)

LLM_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
LLM_API_BASE = "http://localhost:8000/v1"
MAX_TOKENS = 256
RERANK_BATCH_SIZE = 8

QA_PROMPT = (
    "Context information is below.\n{context_str}\n"
    "You must answer in EXACTLY this format, with no other text before or after:\n"
    "1. <entity>\n2. <entity>\n(up to 5 entities, ordered by decreasing confidence)\n"
    "Justification: <brief explanation grounded only in the given context>\n"
    "Do not write any introductory sentence. Do not write in full prose for the entity list. "
    'Start your response immediately with "1."\n'
    "Q: What gene is most commonly mutated in cystic fibrosis?\n"
    "A: 1. CFTR\n2. ABCC7\nJustification: CFTR mutations disrupt chloride channel "
    "function, the underlying cause of cystic fibrosis.\n"
    "---------------------\nQ: {query_str}\nA: "
)

# Prompt budget of the reader. vLLM serves --max-model-len 8192 = prompt + max_tokens; the prompt helper reserves
# num_output (= max_tokens) itself but not the Llama-3.1 chat-template wrapper, so keep a 64-token margin. Prompt tokens
# are counted with the Llama tokenizer, so a context that fits is never split into several reader calls.
CONTEXT_WINDOW = 8192 - 64


# Overflow fallback: if the final context does not fit one reader prompt, drop the lowest-reranked chunk(s) until it
# fits, and log every trigger. "Reranked" = bge-reranker-large score of (question, chunk text), computed only when the
# context overflows; ties drop the later chunk first. The remaining chunks keep their order. The fit test is the
# reader's own packing (CompactAndRefine._make_compact_text_chunks), so the synthesizer's fail-loud check stays in place.
class OverflowFallbackPostprocessor(BaseNodePostprocessor):
    reranker: Any = None
    synth: Any = None
    qid: str = ""
    tag: str = ""
    sink: Any = None

    @classmethod
    def class_name(cls) -> str:
        return "OverflowFallbackPostprocessor"

    def _fits(self, query, nodes):
        try:
            self.synth._make_compact_text_chunks(query, [n.node.get_content(metadata_mode=MetadataMode.LLM) for n in nodes])
            return True
        except RuntimeError:
            return False

    def _postprocess_nodes(self, nodes, query_bundle=None):
        q = query_bundle.query_str
        if self._fits(q, nodes):
            return nodes
        tok = Settings.tokenizer
        ctx = lambda ns: len(tok("".join(n.node.get_content(metadata_mode=MetadataMode.LLM) for n in ns)))
        prompt = lambda ns: len(tok(QA_PROMPT.format(context_str="".join(n.node.get_content(metadata_mode=MetadataMode.LLM) for n in ns), query_str=q)))
        biggest = get_biggest_prompt([self.synth._text_qa_template.partial_format(query_str=q),
                                      self.synth._refine_template.partial_format(query_str=q)])
        budget = self.synth._prompt_helper._get_available_chunk_size(biggest)
        before = dict(n_chunks=len(nodes), context_tokens=ctx(nodes), prompt_tokens=prompt(nodes))
        scores = self.reranker.compute_score([(q, n.node.text) for n in nodes])
        scores = scores if isinstance(scores, list) else [scores]
        keep, dropped = list(nodes), []
        for i in sorted(range(len(nodes)), key=lambda i: (scores[i], -i)):
            if self._fits(q, keep):
                break
            k = keep.index(nodes[i])
            node = keep.pop(k)
            # keep NaivePostprocessor's document-boundary newline if the dropped chunk carried it
            if node.node.text.endswith("\n") and k > 0 and not keep[k - 1].node.text.endswith("\n") \
                    and keep[k - 1].node.id_.split("##")[0] == node.node.id_.split("##")[0]:
                keep[k - 1].node.text += "\n"
            dropped.append(dict(id=node.node.id_, rerank_score=float(scores[i]), tokens=len(tok(node.node.text))))
        if not self._fits(q, keep):
            raise RuntimeError(f"overflow fallback: {self.qid} still does not fit after dropping {len(dropped)} chunks")
        rec = dict(qid=str(self.qid), run=self.tag, budget=budget, before=before,
                   after=dict(n_chunks=len(keep), context_tokens=ctx(keep), prompt_tokens=prompt(keep)), dropped=dropped)
        logger.warning("OVERFLOW-FALLBACK %s", json.dumps(rec))
        if self.sink is not None:
            self.sink.append(rec)
        return keep


# ------------------------------------------------------------------ setup
def init_models(llm_model=LLM_MODEL, llm_api_base=LLM_API_BASE, max_tokens=MAX_TOKENS, timeout=200):
    """The reader (vLLM's OpenAI-compatible server) and the tokenizer that counts its prompt tokens."""
    from transformers import AutoTokenizer

    Settings.llm = OpenAILike(model=llm_model, api_base=llm_api_base, api_key="dummy", is_chat_model=True,
                              request_timeout=timeout, temperature=0.0, max_tokens=max_tokens, context_window=CONTEXT_WINDOW)
    llama_tok = AutoTokenizer.from_pretrained(llm_model)
    Settings.tokenizer = lambda text: llama_tok.encode(text, add_special_tokens=False)


def load_reranker(path, device="cuda", batch_size=RERANK_BATCH_SIZE):
    from FlagEmbedding import FlagReranker

    return FlagReranker(model_name_or_path=path, device=device, batch_size=batch_size)


def make_synthesizer():
    return get_response_synthesizer(response_mode=ResponseMode.COMPACT, text_qa_template=PromptTemplate(QA_PROMPT))


# ------------------------------------------------------------------ per question
def build_chunks(candidates, kg):
    """candidates = [(doc_key, chunk_key, text), ...] -> what KG2RAG's post-processors need."""
    ents, doc_chunks, chunks_index, subkg = [], [], {}, {}
    for doc_key, chunk_key, text in candidates:
        ents.append(doc_key)
        chunks_index.setdefault(doc_key, {})[chunk_key] = text
        triplets = kg.get(doc_key, {}).get(chunk_key)
        if triplets:
            subkg.setdefault(doc_key, {})[chunk_key] = triplets
        doc_chunks.append(TextNode(text=text, id_=f"{doc_key}##{chunk_key}"))
    return ents, doc_chunks, chunks_index, subkg


def ordered_unique_doc_keys(nodes):
    seen, keys = set(), []
    for node in nodes:
        doc_key = node.node.id_.split("##")[0]
        if doc_key not in seen:
            seen.add(doc_key)
            keys.append(doc_key)
    return keys


STEPS = ("seeds", "kg_expansion", "graph_filter", "ordered", "final")


def build_context(question, qid, candidates, seed_items, kg, reranker, synth, tag="", sink=None, trace=None):
    """The KG2RAG context of one question: seeds -> KG expansion -> graph filter -> ordering -> overflow fallback.
    Returns (final nodes, seed documents). With trace={}, records (node id, score, text) after every step."""
    ents, doc_chunks, chunks_index, subkg = build_chunks(candidates, kg)
    nodes = seed_nodes(doc_chunks, seed_items)
    seed_docs = ordered_unique_doc_keys(nodes)
    qb = QueryBundle(question)
    snap = lambda ns: [(n.node.id_, float(n.score) if n.score is not None else None, n.node.text) for n in ns]
    if trace is not None:
        trace["seeds"] = snap(nodes)
    steps = [
        ("kg_expansion", KGRetrievePostProcessor(dataset="bioasq", ents=ents, doc2kg=subkg, chunks_index=chunks_index,
                                                 expansion="entity+siblings")),
        ("graph_filter", GraphFilterPostProcessor(dataset="bioasq", use_tpt=False, topk=TOP_K, ents=ents, doc2kg=subkg,
                                                  chunks_index=chunks_index, reranker=reranker)),
        ("ordered", NaivePostprocessor(dataset="bioasq")),
        ("final", OverflowFallbackPostprocessor(reranker=reranker, synth=synth, qid=str(qid), tag=tag, sink=sink)),
    ]
    for name, pp in steps:
        nodes = pp.postprocess_nodes(nodes, query_bundle=qb)
        if trace is not None:
            trace[name] = snap(nodes)
    return nodes, seed_docs, qb


def answer_question(question, qid, candidates, seed_items, kg, reranker, tag="", sink=None, trace=None):
    """KG2RAG answer of one question. Returns (answer text, supporting [doc_key, chunk_key] pairs, seed documents)."""
    synth = make_synthesizer()
    nodes, seed_docs, qb = build_context(question, qid, candidates, seed_items, kg, reranker, synth, tag, sink, trace)
    try:
        response = synth.synthesize(query=qb, nodes=nodes)
        return response.response, [n.node.id_.split("##") for n in response.source_nodes], seed_docs
    except openai.APIError as e:  # keep going if one question fails
        logger.error("Sample %s failed: %s", qid, e)
        return "", [], seed_docs


def predict(questions, cands, seeds, kg, reranker, result_path, tag="", sink=None, checkpoint_every=20):
    """Answer every question; writes <result_path>.partial every `checkpoint_every` questions.
    cands = {qid: [(doc_key, chunk_key, text), ...]}, seeds = {qid: [[node id, score], ...]}."""
    pred = {"answer": {}, "sp": {}, "seed_docs": {}}
    for i, q in enumerate(tqdm(questions)):
        qid = str(q["id"])
        answer, supporting, seed_docs = answer_question(q["body"], qid, cands[qid], seeds[qid], kg, reranker, tag, sink)
        pred["answer"][qid], pred["sp"][qid], pred["seed_docs"][qid] = answer, supporting, seed_docs
        if (i + 1) % checkpoint_every == 0:
            write_json(pred, result_path + ".partial")
    return pred


def write_json(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)
