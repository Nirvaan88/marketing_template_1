import os
import json
from flask import Flask, render_template, session, redirect, url_for, request, jsonify
from functools import lru_cache

# Optional imports used only when running the OCR/translation endpoints.
# They are imported lazily inside functions to avoid startup failure if transformers/easyocr aren't installed.
# Install requirements (see notes below) if you want the full OCR+translation functionality.

app = Flask(__name__)
app.secret_key = "supersecretkey"   # Needed for sessions

# ---------- existing app code (unchanged routes & logic) ----------
def load_products():
    json_path = os.path.join(app.root_path, "static", "data.json")
    with open(json_path, "r", encoding="utf-8-sig") as f:
        data = json.load(f)
    return data["data"]

@app.route("/")
def home():
    return redirect(url_for("marketing"))

@app.route("/marketing")
def marketing():
    products = load_products()
    selected = session.get("selected_product")
    return render_template("marketing.html", data={'data': products}, selected=selected)

@app.route("/product")
def product_page():
    products = load_products()
    return render_template("product.html", data={'data': products})

@app.route("/select/<item_code>")
def select_product(item_code):
    products = load_products()
    selected = next((p for p in products if p.get("item_code") == item_code), None)
    if selected:
        session["selected_product"] = selected
    return redirect(url_for("show_selected"))

@app.route("/selected")
def show_selected():
    product = session.get("selected_product")
    return render_template("selected.html", product=product)

@app.route("/listing")
def listing():
    products = load_products()
    return render_template("listing.html", products=products)

# ---------- OCR + Translation utilities & endpoints (added) ----------

# Which languages we support by default for translation output
SUPPORTED_TARGET_LANGS = ["hi", "gu", "mr", "ta", "te", "bn", "kn"]

# Cache for loaded translator models/tokenizers
_TRANSLATOR_CACHE = {}

def _try_import_transformers():
    try:
        from transformers import MarianTokenizer, MarianMTModel
        return MarianTokenizer, MarianMTModel
    except Exception as e:
        raise RuntimeError("transformers package not available. Install 'transformers[sentencepiece]' and torch.") from e

def _try_import_easyocr():
    try:
        import easyocr
        return easyocr
    except Exception as e:
        raise RuntimeError("easyocr package not available. Install 'easyocr' and its dependencies.") from e

def _model_name_for(lang):
    """
    Attempt a sensible Marian model id for en -> target language.
    Many Helsinki-NLP models are named "Helsinki-NLP/opus-mt-en-<lang>".
    For some languages that naming might not exist — the loader will try and errors are handled gracefully.
    """
    return f"Helsinki-NLP/opus-mt-en-{lang}"

def translate_text_offline(text: str, target_lang: str):
    """
    Translate English `text` -> `target_lang` using MarianMT if available.
    Returns the translated string or original text on failure.
    Caches models/tokenizers in memory.
    """
    # return original text for empty input
    if not text:
        return ""

    target_lang = target_lang.lower()
    # quick pass: if target is 'en' just return input
    if target_lang in ("en", "eng", "en-us"):
        return text

    # lazy import of transformers
    try:
        MarianTokenizer, MarianMTModel = _try_import_transformers()
    except RuntimeError as imp_err:
        app.logger.warning("transformers not installed: %s", imp_err)
        return text

    model_key = f"en-{target_lang}"
    if model_key not in _TRANSLATOR_CACHE:
        model_name = _model_name_for(target_lang)
        try:
            tokenizer = MarianTokenizer.from_pretrained(model_name)
            model = MarianMTModel.from_pretrained(model_name)
            _TRANSLATOR_CACHE[model_key] = (tokenizer, model)
            app.logger.info("Loaded translation model %s", model_name)
        except Exception as e:
            app.logger.warning("Could not load model %s: %s", model_name, e)
            # store a sentinel to avoid repeated attempts
            _TRANSLATOR_CACHE[model_key] = None
            return text

    cached = _TRANSLATOR_CACHE.get(model_key)
    if not cached:
        return text

    tokenizer, model = cached
    try:
        # prepare input and translate (CPU by default)
        batch = tokenizer.prepare_seq2seq_batch([text], return_tensors="pt") if hasattr(tokenizer, "prepare_seq2seq_batch") else tokenizer([text], return_tensors="pt", padding=True)
        translated = model.generate(**batch)
        out = tokenizer.batch_decode(translated, skip_special_tokens=True)[0]
        return out
    except Exception as e:
        app.logger.warning("Translation failed for lang %s: %s", target_lang, e)
        return text

@app.route("/api/ocr_translate", methods=["POST"])
def api_ocr_translate():
    """
    Accepts JSON: { "text": "<english text>", "langs": ["hi","gu", ...] }
    If 'langs' absent - uses SUPPORTED_TARGET_LANGS.
    Returns:
      { "source": "<original text>", "translations": { "hi": "...", ... } }
    This endpoint is what your front-end calls in the HTML you provided.
    """
    data = request.get_json(force=True, silent=True)
    if not data:
        return jsonify({"error": "Invalid JSON"}), 400

    text = data.get("text", "") or ""
    langs = data.get("langs") or SUPPORTED_TARGET_LANGS

    if not isinstance(langs, (list, tuple)):
        return jsonify({"error": "langs should be an array of language codes"}), 400

    translations = {}
    for lang in langs:
        try:
            translated = translate_text_offline(text, lang)
            translations[lang] = translated
        except Exception as e:
            app.logger.exception("Error translating to %s: %s", lang, e)
            translations[lang] = text  # fallback to original

    return jsonify({"source": text, "translations": translations}), 200

# ---------- Endpoints added. App run below ----------

if __name__ == "__main__":
    # dev mode. In production use a WSGI server.
    app.run(host="0.0.0.0", port=5000, debug=True)
