from flask import Blueprint, render_template, request, jsonify, Response
from .ner import extract_entities, summarize_labels, MODELS
from spacy import displacy
import pandas as pd
import io

bp = Blueprint('main', __name__)

@bp.route('/', methods=['GET'])
def index():
    return render_template('index.html', models=MODELS)

@bp.route('/compare', methods=['GET'])
def compare():
    return render_template('compare.html', models=MODELS)

@bp.route('/analyze', methods=['POST'])
def analyze():
    text = request.form.get('text', '').strip()
    model_key = request.form.get('model', 'sm')
    use_rules = request.form.get('rules', 'off') == 'on'

    if not text:
        return jsonify({"ok": False, "error": "No text provided."}), 400

    doc, ents = extract_entities(text, model_key=model_key, use_rules=use_rules)
    html = displacy.render(doc, style="ent", minify=True)
    counts = summarize_labels(ents)

    return jsonify({"ok": True, "html": html, "entities": ents, "counts": counts})

@bp.route('/analyze_dual', methods=['POST'])
def analyze_dual():
    text = request.form.get('text', '').strip()
    model_a = request.form.get('model_a', 'sm')
    model_b = request.form.get('model_b', 'trf')
    rules_a = request.form.get('rules_a', 'off') == 'on'
    rules_b = request.form.get('rules_b', 'off') == 'on'

    if not text:
        return jsonify({"ok": False, "error": "No text provided."}), 400

    docA, entsA = extract_entities(text, model_key=model_a, use_rules=rules_a)
    docB, entsB = extract_entities(text, model_key=model_b, use_rules=rules_b)

    htmlA = displacy.render(docA, style="ent", minify=True)
    htmlB = displacy.render(docB, style="ent", minify=True)

    countsA = summarize_labels(entsA)
    countsB = summarize_labels(entsB)

    return jsonify({
        "ok": True,
        "left": {"html": htmlA, "entities": entsA, "counts": countsA},
        "right": {"html": htmlB, "entities": entsB, "counts": countsB}
    })

@bp.route('/download_csv', methods=['POST'])
def download_csv():
    data = request.get_json(force=True)
    ents = data.get("entities", [])
    if not ents:
        return jsonify({"ok": False, "error": "No entities to export."}), 400
    df = pd.DataFrame(ents)
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    csv_str = buf.getvalue()
    return Response(
        csv_str,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=entities.csv"}
    )
