"""Loopback-only educational prediction form. No session or submission storage."""
import math
import re
import sys
from pathlib import Path
from time import perf_counter

from flask import Flask, render_template, request
from werkzeug.exceptions import HTTPException, SecurityError
from werkzeug.serving import WSGIRequestHandler

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from webapp import forest
from webapp.schema import EXAMPLES, FIELDS, GROUPS, INFO, RAW, display

# Extend the display menu without changing the fingerprinted training schema.
FORM_INFO = {**INFO, "sex": (INFO["sex"][0], (*INFO["sex"][1], "Other"))}


def validate(form, state):
    if any(k not in FORM_INFO and k not in FIELDS or len(form.getlist(k)) != 1 for k in form):
        raise ValueError("Unexpected or duplicate fields")
    values, errors = {}, {}
    for name, (label, options) in FORM_INFO.items():
        value = form.get(name, "").strip()
        if (len(value) > 60 or not value.isprintable() and value or
                options and value and value not in options):
            errors[name] = f"Check {label.lower()}."
        else:
            values[name] = value
    for key in RAW:
        field = FIELDS[key]
        value = form.get(key, "").strip()
        if not value:
            errors[key] = "Required."
        elif field.choices:
            if value not in field.choices:
                errors[key] = "Choose a listed option."
            else:
                values[key] = value
        else:
            low, high = state["minimum"][key], state["maximum"][key]
            if not re.fullmatch(r"[0-9]{1,10}(?:\.[0-9]{1,10})?", value):
                errors[key] = "Enter a number using decimal digits."
            elif not math.isfinite(float(value)) or not low <= float(value) <= high:
                errors[key] = f"Use the dataset range {low:g}–{high:g}."
            else:
                values[key] = value
    return values, errors


def create_app():
    app = Flask(__name__)
    app.config.update(DEBUG=False, MAX_CONTENT_LENGTH=8192, TRUSTED_HOSTS=["127.0.0.1","localhost"])
    model = forest.load()
    app.jinja_env.globals.update(groups=GROUPS, info=FORM_INFO, display=display, examples=EXAMPLES,
                                 state=model["state"])

    @app.after_request
    def private(response):
        response.headers.update({
            "Cache-Control": "no-store", "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": ("default-src 'self'; object-src 'none'; base-uri 'none'; "
                                        "form-action 'self'; frame-ancestors 'none'; connect-src 'none'")})
        return response

    @app.get("/")
    @app.get("/predict")
    def home():
        return render_template("form.html", values={}, errors={})

    @app.post("/predict")
    def predict():
        if request.mimetype != "application/x-www-form-urlencoded" or request.args:
            return render_template("error.html"), 400
        try:
            values, errors = validate(request.form, model["state"])
        except ValueError:
            return render_template("error.html"), 400
        if errors:
            return render_template("form.html", values=values, errors=errors), 422
        clinical = {key: values[key] for key in RAW}
        start = perf_counter()
        label = forest.classify(model, clinical)
        elapsed = (perf_counter()-start)*1000
        return render_template("result.html", values=values, label=label, elapsed=elapsed)

    @app.errorhandler(Exception)
    def failure(exc):
        # Never include request data, local paths or exception text in responses.
        if isinstance(exc, SecurityError):
            # Host validation can fail before Flask has a URL adapter for templates.
            return "Bad request", 400, {"Content-Type": "text/plain; charset=utf-8"}
        status = exc.code if isinstance(exc, HTTPException) else 500
        return render_template("error.html"), status

    return app


class PrivateHandler(WSGIRequestHandler):
    def log_request(self, code="-", size="-"):
        # Suppress URLs, including unsolicited query strings.
        pass


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5000, debug=False, use_reloader=False,
                     request_handler=PrivateHandler, load_dotenv=False)
