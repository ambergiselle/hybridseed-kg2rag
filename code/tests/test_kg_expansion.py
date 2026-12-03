"""Unit tests for the entity+siblings KG expansion and its two building blocks: KG2RAG's original expansion
(_title_expand, which on BioASQ adds only sibling chunks) and the entity-linked expansion (entity_expand).

Run from code/:  python -m pytest tests -q
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from llama_index.core.schema import NodeWithScore, TextNode

from util.kg_post_processor import KGRetrievePostProcessor, build_entity_index, entity_expand


def make_pool(triplets_by_chunk):
    """{(doc, chunk): [[h, r, t], ...]} -> (ents, doc2kg, chunks_index)."""
    ents, doc2kg, chunks_index = [], {}, {}
    for (doc, chunk), triplets in triplets_by_chunk.items():
        ents.append(doc)
        chunks_index.setdefault(doc, {})[chunk] = f"text of {doc}/{chunk}"
        if triplets:
            doc2kg.setdefault(doc, {})[chunk] = triplets
    return ents, doc2kg, chunks_index


def seed(doc, chunk, score):
    return NodeWithScore(node=TextNode(id_=f"{doc}##{chunk}", text=""), score=score)


def expand(mode, pool, seeds):
    """mode: "title" (KG2RAG's original step), "entity" (entity links) or "entity+siblings" (the pipeline)."""
    ents, doc2kg, chunks_index = pool
    pp = KGRetrievePostProcessor(dataset="bioasq", ents=ents, doc2kg=doc2kg, chunks_index=chunks_index)
    run = {"title": pp._title_expand, "entity": lambda ns: entity_expand(pp, ns), "entity+siblings": pp._postprocess_nodes}
    out = run[mode](list(seeds))
    added = out[len(seeds):]
    return {n.node.id_: round(n.score, 9) for n in added}


def title_style_pool():
    """HotpotQA-style pool: entity names equal doc keys, and every chunk of a doc
    mentions its own title. Seed a1 links to doc B; doc C is a seed with no other
    chunks; ten distractor docs share nothing with anyone."""
    t = {
        ("A", "a1"): [["A", "mentions", "B"], ["A", "is", "x_a"]],
        ("A", "a2"): [["A", "has", "y_a"]],
        ("B", "b1"): [["B", "is", "x_b"]],
        ("B", "b2"): [["B", "has", "y_b"]],
        ("C", "c1"): [["C", "is", "x_c"]],
    }
    for i in range(10):
        t[(f"D{i}", f"d{i}")] = [[f"D{i}", "is", f"z{i}"]]
    return make_pool(t)


def test_entity_mode_matches_title_mode_when_entities_are_doc_keys():
    pool = title_style_pool()
    seeds = [seed("A", "a1", 0.9), seed("C", "c1", 0.5)]
    title = expand("title", pool, seeds)
    entity = expand("entity", pool, seeds)
    assert set(title) == {"A##a2", "B##b1", "B##b2"}
    assert entity == title  # same chunks and same scores


def test_default_is_entity_plus_siblings():
    ents, doc2kg, chunks_index = title_style_pool()
    pp = KGRetrievePostProcessor(dataset="bioasq", ents=ents, doc2kg=doc2kg, chunks_index=chunks_index)
    assert pp.expansion == "entity+siblings"


def test_title_mode_adds_nothing_from_triplets_when_entities_are_not_doc_keys():
    """The BioASQ failure: doc keys are URLs, so triplet entities never match them."""
    pool = make_pool({
        ("http_pubmed_1", "s1"): [["BRCA1", "causes", "breast cancer"]],
        ("ragmini_7", "ragmini_7"): [["BRCA1", "is", "a gene"]],
        **{(f"ragmini_{i}", f"ragmini_{i}"): [[f"e{i}", "is", f"f{i}"]] for i in range(10, 20)},
    })
    seeds = [seed("http_pubmed_1", "s1", 0.8)]
    assert expand("title", pool, seeds) == {}
    assert set(expand("entity", pool, seeds)) == {"ragmini_7##ragmini_7"}


def test_normalisation_stop_entities_and_hubs():
    t = {
        ("S", "s"): [["BRCA1.", "binds", "We"], ["Patients", "have", "hub"]],
        ("N", "n"): [["  brca1 ", "is", "a gene"]],      # same entity after normalisation
        ("W", "w"): [["we", "studied", "q1"]],            # stop entity only
        ("P", "p"): [["patients", "had", "q2"]],          # stop entity only
    }
    for i in range(4):                                    # 'hub' in 5 of 12 chunks > 30%
        t[(f"H{i}", f"h{i}")] = [["hub", "is", f"h{i}x"]]
    for i in range(4):
        t[(f"D{i}", f"d{i}")] = [[f"d{i}x", "is", f"d{i}y"]]
    ents, doc2kg, chunks_index = make_pool(t)
    ent2chunks, _ = build_entity_index(doc2kg, chunks_index, hub_frac=0.3)
    assert "brca1" in ent2chunks and "we" not in ent2chunks and "patients" not in ent2chunks
    assert "hub" not in ent2chunks
    assert set(expand("entity", (ents, doc2kg, chunks_index), [seed("S", "s", 0.7)])) == {"N##n"}


def test_already_retrieved_chunks_are_not_added():
    pool = title_style_pool()
    seeds = [seed("A", "a1", 0.9), seed("B", "b1", 0.6)]
    added = expand("entity", pool, seeds)
    assert "B##b1" not in added and "A##a1" not in added
    assert {"A##a2", "B##b2"} <= set(added)


def bioasq_style_pool():
    """URL doc keys. Seed doc P1 has an unretrieved sibling s2 with no shared entity
    (only title mode's sibling step finds it); distractor ragmini_7 shares BRCA1
    with the seed (only entity mode finds it)."""
    t = {
        ("http_pubmed_1", "s1"): [["BRCA1", "causes", "breast cancer"]],
        ("http_pubmed_1", "s2"): [["TP53", "regulates", "apoptosis"]],
        ("ragmini_7", "ragmini_7"): [["brca1", "is", "a gene"]],
    }
    for i in range(10, 20):
        t[(f"ragmini_{i}", f"ragmini_{i}")] = [[f"e{i}", "is", f"f{i}"]]
    return make_pool(t)


def test_entity_plus_siblings_is_union_of_title_and_entity():
    pool = bioasq_style_pool()
    seeds = [seed("http_pubmed_1", "s1", 0.8), seed("ragmini_12", "ragmini_12", 0.3)]
    title = expand("title", pool, seeds)
    entity = expand("entity", pool, seeds)
    both = expand("entity+siblings", pool, seeds)
    assert set(title) == {"http_pubmed_1##s2"}          # sibling of the highly related seed doc
    assert set(entity) == {"ragmini_7##ragmini_7"}      # shares normalised 'brca1'
    assert both == {**title, **entity}                  # disjoint here, so scores carry over


def test_entity_plus_siblings_keeps_max_score_on_overlap():
    pool = title_style_pool()
    seeds = [seed("A", "a1", 0.9), seed("C", "c1", 0.5)]
    title, entity = expand("title", pool, seeds), expand("entity", pool, seeds)
    both = expand("entity+siblings", pool, seeds)
    assert set(both) == set(title) | set(entity)
    assert all(both[c] == max(title.get(c, -1e9), entity.get(c, -1e9)) for c in both)


def test_unknown_mode_raises():
    import pytest
    ents, doc2kg, chunks_index = title_style_pool()
    pp = KGRetrievePostProcessor(dataset="bioasq", ents=ents, doc2kg=doc2kg,
                                 chunks_index=chunks_index, expansion="bogus")
    with pytest.raises(ValueError):
        pp._postprocess_nodes([seed("A", "a1", 0.9)])
