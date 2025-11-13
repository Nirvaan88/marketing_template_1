# import os
# import json
# from flask import Flask, render_template, session, redirect, url_for

# app = Flask(__name__)
# app.secret_key = "supersecretkey"   # Needed for sessions

# # Load products once from JSON
# def load_products():
#     json_path = os.path.join(app.root_path, "static", "data.json")
#     with open(json_path, "r", encoding="utf-8-sig") as f:
#         data = json.load(f)
#     return data["data"]
# # Redirect root to marketing page
# @app.route("/")
# def home():
#     return redirect(url_for("marketing"))

# # Marketing page now also receives the session’s selected product
# @app.route("/marketing")
# def marketing():
#     products = load_products()
#     selected = session.get("selected_product")
#     # Passing products in a "data" key and the selected product.
#     return render_template("marketing.html", data={'data': products}, selected=selected)

# # New Product page that implements the same functionality as marketing page
# @app.route("/product")
# def product_page():
#     products = load_products()
#     # Pass the products to a new product.html template (which you create similar to marketing.html)
#     return render_template("product.html", data={'data': products})


# @app.route("/select/<item_code>")
# def select_product(item_code):
#     """Store selected product in session"""
#     products = load_products()
#     selected = next((p for p in products if p.get("item_code") == item_code), None)
#     if selected:
#         session["selected_product"] = selected
#     return redirect(url_for("show_selected"))

# @app.route("/selected")
# def show_selected():
#     """Show the selected product from session"""
#     product = session.get("selected_product")
#     return render_template("selected.html", product=product)

# @app.route("/listing")
# def listing():
#     products = load_products()         # load products from data.json
#     return render_template("listing.html", products=products)

# if __name__ == "__main__":
#     app.run(debug=True)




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

# @app.route("/api/ocr_image", methods=["POST"])
# def api_ocr_image():
#     """
#     Accepts multipart/form-data with 'image' file.
#     Runs EasyOCR to extract text, then translates to SUPPORTED_TARGET_LANGS.
#     Returns: { extracted_text: "...", translations: { "hi": "...", ... } }
#     """
#     if "image" not in request.files:
#         return jsonify({"error": "No file field 'image' in request"}), 400

#     file = request.files["image"]
#     if file.filename == "":
#         return jsonify({"error": "Empty filename"}), 400

#     # lazy import easyocr
#     try:
#         easyocr = _try_import_easyocr()
#     except RuntimeError as imp_err:
#         return jsonify({"error": str(imp_err)}), 500

#     # create reader once per process (cache via lru_cache)
#     @lru_cache(maxsize=1)
#     def _get_reader():
#         # English plus common Indic scripts — EasyOCR uses language codes like 'en', 'hi', 'bn', 'gu', 'kn', 'ta', 'te', 'mr'
#         langs = ["en", "hi", "bn", "gu", "kn", "ta", "te", "mr"]
#         try:
#             reader = easyocr.Reader(langs, gpu=False)  # set gpu=True if you have GPU & CUDA
#             return reader
#         except Exception as e:
#             raise RuntimeError("Failed to initialize EasyOCR reader: %s" % e)

#     try:
#         reader = _get_reader()
#     except RuntimeError as e:
#         return jsonify({"error": str(e)}), 500

#     # read the image bytes
#     img_bytes = file.read()
#     # EasyOCR accepts numpy arrays or image paths; we can pass bytes via temporary file - but Reader.readtext supports image bytes directly
#     try:
#         results = reader.readtext(img_bytes)
#         # results is list of tuples: (bbox, text, confidence)
#         extracted = " ".join([r[1] for r in results]) if results else ""
#     except Exception as e:
#         app.logger.exception("OCR failed: %s", e)
#         return jsonify({"error": "OCR failed", "details": str(e)}), 500

#     # translate extracted text
#     translations = {}
#     for lang in SUPPORTED_TARGET_LANGS:
#         translations[lang] = translate_text_offline(extracted, lang)

# ---------- Endpoints added. App run below ----------

if __name__ == "__main__":
    # dev mode. In production use a WSGI server.
    app.run(host="0.0.0.0", port=5000, debug=True)

# Map UI code -> (tesseract_lang, font_filename, deep-translator target code)
LANG_MAP = {
    "en": ("eng", "NotoSans-Regular.ttf", "en"),
    "hi": ("hin", "NotoSansDevanagari-Regular.ttf", "hi"),
    "mr": ("mar", "NotoSansDevanagari-Regular.ttf", "mr"),
    "gu": ("guj", "NotoSansGujarati-Regular.ttf", "gu"),
    "ta": ("tam", "NotoSansTamil-Regular.ttf", "ta"),
    # add more if needed
}

HTML_FORM = """
<!doctype html>
<title>Translate image text</title>
<h2>Upload image and select language</h2>
<form method=post enctype=multipart/form-data>
  <input type=file name=image accept="image/*" required>
  <select name=lang>
    <option value="en">English</option>
    <option value="hi">Hindi</option>
    <option value="mr">Marathi</option>
    <option value="gu">Gujarati</option>
    <option value="ta">Tamil</option>
  </select>
  <button type=submit>Translate</button>
</form>
<p>Note: fonts must be in <code>fonts/</code>, and Tesseract language packs installed.</p>
"""

def ocr_boxes(image_pil, tesseract_lang="eng", conf_threshold=30):
    # returns list of dicts: {'text': text, 'conf': conf, 'box': (x,y,w,h)}
    data = pytesseract.image_to_data(image_pil, lang=tesseract_lang, output_type=pytesseract.Output.DICT)
    boxes = []
    n = len(data['level'])
    for i in range(n):
        text = (data['text'][i] or "").strip()
        conf_raw = data['conf'][i]
        try:
            conf = float(conf_raw)
        except:
            conf = -1
        if text and conf > conf_threshold:
            x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
            boxes.append({'text': text, 'conf': conf, 'box': (x, y, w, h)})
    return boxes

def translate_texts(texts, target_code):
    if target_code == "en":
        return texts[:]  # no translation
    out = []
    for t in texts:
        try:
            tr = GoogleTranslator(source='auto', target=target_code).translate(t)
            out.append(tr)
        except Exception as e:
            print("Translation failed for:", t, "err:", e)
            out.append(t)
    return out

def fit_font_for_box(draw, text, font_path, box_w, box_h, max_font=200, min_font=6):
    # Try to find a font size that fits text into box (with wrapping).
    # Start from max_font and reduce.
    for size in range(max_font, min_font-1, -2):
        font = ImageFont.truetype(font_path, size=size)
        # naive wrap by splitting into chars/words to see if fits width
        lines = []
        # try wrapping by words
        words = text.split()
        if not words:
            lines = [text]
        else:
            line = words[0]
            for w in words[1:]:
                test = line + " " + w
                w_test, h_test = draw.textsize(test, font=font)
                if w_test <= box_w:
                    line = test
                else:
                    lines.append(line)
                    line = w
            lines.append(line)
        total_h = sum(draw.textsize(line, font=font)[1] for line in lines)
        max_line_w = max((draw.textsize(line, font=font)[0] for line in lines), default=0)
        if total_h <= box_h and max_line_w <= box_w:
            return font, lines
    # fallback smallest font and naive wrap to fit height
    font = ImageFont.truetype(font_path, size=min_font)
    # simple wrap into equal sized chunks
    chars_per_line = max(1, int(box_w / max(4, draw.textsize("a", font=font)[0])))
    wrapper = textwrap.TextWrapper(width=chars_per_line)
    lines = wrapper.wrap(text)
    return font, lines

def replace_text_in_image(img_pil, boxes, translations, font_path):
    img = img_pil.convert("RGBA")
    draw = ImageDraw.Draw(img)
    for idx, b in enumerate(boxes):
        x,y,w,h = b['box']
        tr = translations[idx]
        # Padding so text doesn't touch edges
        pad_x = max(2, int(w * 0.06))
        pad_y = max(1, int(h * 0.06))
        rx, ry, rw, rh = x - pad_x, y - pad_y, w + pad_x*2, h + pad_y*2

        # Clamp to image
        rx = max(0, rx); ry = max(0, ry)
        if rx + rw > img.width: rw = img.width - rx
        if ry + rh > img.height: rh = img.height - ry

        # Sample background color from area above the box if available, else white
        sample_x = max(0, x-1); sample_y = max(0, y-1)
        try:
            sampled = img.getpixel((sample_x, sample_y))
        except:
            sampled = (255,255,255,255)
        # If background has alpha, use RGB
        fill_color = sampled if len(sampled) >= 3 else (255,255,255,255)

        # Draw filled rectangle to cover old text
        draw.rectangle([rx, ry, rx+rw, ry+rh], fill=fill_color)

        # Fit font
        try:
            font_path_full = os.path.join(FONTS_DIR, font_path)
            font, lines = fit_font_for_box(draw, tr, font_path_full, rw, rh)
        except Exception as e:
            # fallback to default
            font = ImageFont.truetype(os.path.join(FONTS_DIR, "NotoSans-Regular.ttf"), size=12)
            lines = [tr]

        # Determine vertical start so text is centered in box
        line_heights = [draw.textsize(line, font=font)[1] for line in lines]
        total_h = sum(line_heights)
        cur_y = ry + max(0, (rh - total_h)//2)

        # Choose text color contrasting to background (simple heuristic)
        r,g,b = fill_color[0], fill_color[1], fill_color[2]
        luminance = 0.299*r + 0.587*g + 0.114*b
        text_color = (0,0,0) if luminance > 180 else (255,255,255)

        for i, line in enumerate(lines):
            w_line, h_line = draw.textsize(line, font=font)
            cur_x = rx + max(0, (rw - w_line)//2)
            draw.text((cur_x, cur_y), line, font=font, fill=text_color)
            cur_y += h_line

    return img

@app.route("/", methods=["GET","POST"])
def index():
    if request.method == "GET":
        return render_template_string(HTML_FORM)
    # POST: process image
    f = request.files.get("image")
    lang = request.form.get("lang", "en")
    if not f:
        return "No file", 400
    if lang not in LANG_MAP:
        return "Unsupported language", 400

    tesseract_lang, font_filename, target_code = LANG_MAP[lang]
    image = Image.open(f.stream).convert("RGB")
    # scale up small images for better OCR
    if max(image.size) < 1000:
        scale = int(math.ceil(1000.0 / max(image.size)))
        new_size = (int(image.width*scale), int(image.height*scale))
        image = image.resize(new_size, Image.LANCZOS)

    boxes = ocr_boxes(image, tesseract_lang, conf_threshold=30)
    if not boxes:
        return "No readable text found (try lower noise or higher contrast)", 200

    texts = [b['text'] for b in boxes]
    translations = translate_texts(texts, target_code)

    out_img = replace_text_in_image(image, boxes, translations, font_filename)

    # send back image
    bio = io.BytesIO()
    out_img.convert("RGB").save(bio, "JPEG", quality=90)
    bio.seek(0)
    return send_file(bio, mimetype="image/jpeg", download_name="translated.jpg")

if __name__ == "__main__":
    app.run(debug=True)
