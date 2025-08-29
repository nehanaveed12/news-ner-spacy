from typing import List, Dict, Tuple
import spacy
from spacy.pipeline import EntityRuler
from pathlib import Path

MODELS = {
    "sm": "en_core_web_sm",
    "trf": "en_core_web_trf",
}

_cache = {}

def load_nlp(key: str = "sm", use_rules: bool = False):
    if key not in MODELS:
        raise ValueError(f"Unknown model key: {key}. Use one of: {list(MODELS.keys())}")
    cache_key = f"{key}|rules={use_rules}"
    if cache_key in _cache:
        return _cache[cache_key]

    nlp = spacy.load(MODELS[key])

    if use_rules:
        rules_path = Path(__file__).parent.parent / "data" / "rules.jsonl"
        if rules_path.exists():
            ruler = nlp.add_pipe("entity_ruler", name="custom_entity_ruler", before="ner")
            ruler.from_disk(rules_path)

    _cache[cache_key] = nlp
    return nlp

def extract_entities(text: str, model_key: str = "sm", use_rules: bool = False):
    nlp = load_nlp(model_key, use_rules=use_rules)
    doc = nlp(text)
    ents = [{
        "text": ent.text,
        "label": ent.label_,
        "start_char": ent.start_char,
        "end_char": ent.end_char
    } for ent in doc.ents]
    return doc, ents

def summarize_labels(entities: List[Dict]) -> Dict[str, int]:
    counts = {}
    for e in entities:
        counts[e["label"]] = counts.get(e["label"], 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
