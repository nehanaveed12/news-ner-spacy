import argparse
from typing import List, Tuple, Dict, Iterable
from app.ner import load_nlp
from collections import defaultdict
from tqdm import tqdm

def read_conll(path: str):
    sent = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                if sent:
                    yield sent
                    sent = []
                continue
            if line.startswith('-DOCSTART-'):
                continue
            parts = line.split()
            token = parts[0]
            tag = parts[-1]
            sent.append((token, tag))
    if sent:
        yield sent

def spans_from_iob(tokens_tags: List[Tuple[str,str]]):
    spans = []
    start = None
    cur_label = None
    for i, (_, tag) in enumerate(tokens_tags):
        if tag == 'O':
            if start is not None:
                spans.append((start, i-1, cur_label))
                start = None
                cur_label = None
            continue
        prefix, label = tag.split('-', 1)
        if prefix == 'B':
            if start is not None:
                spans.append((start, i-1, cur_label))
            start = i
            cur_label = label
        elif prefix == 'I':
            pass
    if start is not None:
        spans.append((start, len(tokens_tags)-1, cur_label))
    return spans

def spans_from_spacy(doc):
    return [(ent.start, ent.end-1, ent.label_) for ent in doc.ents]

def align_labels(label: str) -> str:
    mapping = {
        'PERSON': 'PER',
        'ORG': 'ORG',
        'GPE': 'LOC',
        'LOC': 'LOC',
        'NORP': 'MISC',
        'FAC': 'MISC',
        'WORK_OF_ART': 'MISC',
        'EVENT': 'MISC',
        'PRODUCT': 'MISC',
        'LANGUAGE': 'MISC',
        'LAW': 'MISC',
        'DATE': 'MISC',
        'TIME': 'MISC',
        'PERCENT': 'MISC',
        'MONEY': 'MISC',
        'QUANTITY': 'MISC',
        'ORDINAL': 'MISC',
        'CARDINAL': 'MISC',
    }
    return mapping.get(label, label)

def prf1(gold, pred):
    gold_set = set((s,e,l) for s,e,l in gold)
    pred_set = set((s,e,l) for s,e,l in pred)
    tp = len(gold_set & pred_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)
    precision = tp / (tp + fp) if (tp+fp) else 0.0
    recall = tp / (tp + fn) if (tp+fn) else 0.0
    f1 = 2*precision*recall / (precision+recall) if (precision+recall) else 0.0
    return precision, recall, f1

def main():
    ap = argparse.ArgumentParser(description='Evaluate spaCy NER on CoNLL03 (macro-avg over sentences).')
    ap.add_argument('--model1', default='sm', choices=['sm','trf'])
    ap.add_argument('--model2', default='trf', choices=['sm','trf'])
    ap.add_argument('--conll', required=True, help='Path to CoNLL file (e.g., eng.testa)')
    ap.add_argument('--rules', action='store_true', help='Enable EntityRuler in both models')
    args = ap.parse_args()

    nlp1 = load_nlp(args.model1, use_rules=args.rules)
    nlp2 = load_nlp(args.model2, use_rules=args.rules)

    total = 0
    p1=r1=f1_1=0.0
    p2=r2=f1_2=0.0

    for sent in tqdm(read_conll(args.conll)):
        tokens = [t for t,_ in sent]
        gold = [(s,e,lab.split('-',1)[-1]) for s,e,lab in spans_from_iob(sent)]
        doc1 = nlp1(' '.join(tokens))
        doc2 = nlp2(' '.join(tokens))
        pred1 = [(s,e,align_labels(l)) for s,e,l in spans_from_spacy(doc1)]
        pred2 = [(s,e,align_labels(l)) for s,e,l in spans_from_spacy(doc2)]
        pr1,re1,f11 = prf1(gold, pred1)
        pr2,re2,f12 = prf1(gold, pred2)
        p1 += pr1; r1 += re1; f1_1 += f11
        p2 += pr2; r2 += re2; f1_2 += f12
        total += 1

    def pct(x): return 100.0 * x / total if total else 0.0
    print("\n=== Results (macro-avg over sentences) ===")
    print(f"Samples: {total}")
    print(f"Model {args.model1}: P={pct(p1):.2f} R={pct(r1):.2f} F1={pct(f1_1):.2f}")
    print(f"Model {args.model2}: P={pct(p2):.2f} R={pct(r2):.2f} F1={pct(f1_2):.2f}")
    print("(Add --rules to include custom EntityRuler.)")

if __name__ == '__main__':
    main()
