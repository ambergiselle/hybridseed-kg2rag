"""Answer scoring for BioASQ factoid questions.

The reader answers with a numbered list of up to 5 entities and a justification. Strict accuracy (SAcc): the top-1
entity contains a gold synonym; lenient accuracy (LAcc): any of the top 5 does (after lower-casing and removing
punctuation). ROUGE-2 F1: the justification against the first BioASQ ideal answer (stemmed).
"""

import re

from rouge_score import rouge_scorer

SCORER = rouge_scorer.RougeScorer(['rouge2'], use_stemmer=True)


# ----------------------------- parsing ------------------------------------- #

def split_justification(pred_text):
    if 'Justification:' in pred_text:
        list_part, justification = pred_text.split('Justification:', 1)
        return list_part, justification
    return pred_text, ''


def parse_response(pred_text):
    """Return (top-5 entities, justification). Prose answers fall back to one entity."""
    list_part, justification = split_justification(pred_text)
    entities = []
    for line in list_part.strip().split('\n'):
        m = re.match(r'\d+\.\s*(.+)', line.strip())
        if m:
            entities.append(m.group(1).strip().lower())
    if not entities:
        entities = [pred_text.strip().lower()]
        if not justification:
            justification = pred_text.strip()
    return entities[:5], justification.strip()


def normalize(s):
    return re.sub(r'[^\w\s]', '', s.lower()).strip()


# ----------------------------- metrics ------------------------------------- #

def factoid_scores(pred_entities, gold_groups):
    """SAcc, LAcc, MRR. A prediction matches if it contains any gold synonym."""
    gold = {normalize(a) for g in gold_groups for a in (g if isinstance(g, list) else [g])}
    preds = [normalize(e) for e in pred_entities]
    hit = lambda p: any(g in p for g in gold)

    sacc = int(bool(preds) and hit(preds[0]))
    lacc = int(any(hit(p) for p in preds))
    mrr = next((1.0 / r for r, p in enumerate(preds, start=1) if hit(p)), 0.0)
    return sacc, lacc, mrr


def ideal_answer_text(ideal):
    if isinstance(ideal, list):
        return ideal[0] if ideal else ''
    return ideal or ''


def rouge2(ideal, justification):
    """ROUGE-2 F1 of a justification against an ideal answer, or None if either is empty."""
    return SCORER.score(ideal, justification)["rouge2"].fmeasure if (justification and ideal) else None
