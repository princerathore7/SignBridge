# from flask import Flask, request, jsonify
# from flask_cors import CORS

# import requests
# import base64
# import os
# import re
# import io
# from routes.signspecialist import signspecialist_bp
# from PIL import Image, UnidentifiedImageError


# # =========================================================
# # APP CONFIGURATION
# # =========================================================

# app = Flask(__name__)

# # =========================================================
# # CORS CONFIGURATION
# # =========================================================

# app = Flask(__name__)

# CORS(
#     app,
#     origins=[
#         "http://127.0.0.1:5500",
#         "http://localhost:5500"
#     ],
#     methods=["GET", "POST", "OPTIONS"],
#     allow_headers=["Content-Type", "Authorization"],
#     supports_credentials=False
# )

# app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024
# # =========================================================
# # OLLAMA CONFIGURATION
# # =========================================================

# OLLAMA_URL = os.getenv(
#     "OLLAMA_URL",
#     "http://localhost:11434"
# )

# OLLAMA_MODEL = os.getenv(
#     "OLLAMA_MODEL",
#     "qwen2.5vl:7b"
# )

# # Default language: Indian Sign Language
# SIGN_LANGUAGE = os.getenv(
#     "SIGN_LANGUAGE",
#     "ISL"
# )
# app.register_blueprint(signspecialist_bp)

# # =========================================================
# # AI SYSTEM PROMPT
# # =========================================================

# SYSTEM_PROMPT = """
# You are SignBridgeAI, a visual sign-language recognition assistant.

# Your task is to examine images containing human hands and identify
# visible sign-language gestures.

# SIGN LANGUAGE:
# The requested sign language is {language}.

# IMPORTANT RULES:

# 1. Carefully examine the visible hand shape, finger positions,
#    palm orientation and hand placement.

# 2. If both hands are visible, examine both hands.

# 3. Do not invent a gesture or translation.

# 4. If the image is unclear, return:
#    "Unable to recognize gesture".

# 5. Distinguish between fingerspelling letters and actual signs.

# 6. Do not assume that every hand pose represents an alphabet letter.

# 7. A single image cannot reliably establish a complete dynamic
#    sign-language gesture or sentence.

# 8. Do not create a sentence from an isolated hand pose.

# 9. If the image does not contain a recognizable sign,
#    clearly say that the gesture is uncertain.

# 10. Return a concise answer.

# Use this response format:

# Recognized Gesture: [gesture or uncertain]

# Left Hand: [observation]

# Right Hand: [observation]

# Possible Meaning: [meaning or uncertain]

# Confidence: [Low / Medium / High]

# Explanation: [brief explanation]
# """.format(language=SIGN_LANGUAGE)


# # =========================================================
# # HEALTH CHECK
# # =========================================================

# @app.route("/", methods=["GET"])
# def home():

#     return jsonify({
#         "status": "online",
#         "project": "SignBridgeAI",
#         "backend": "Flask",
#         "ai_model": OLLAMA_MODEL,
#         "sign_language": SIGN_LANGUAGE
#     })


# # =========================================================
# # OLLAMA CONNECTION CHECK
# # =========================================================

# @app.route("/api/health", methods=["GET"])
# def health():

#     try:

#         response = requests.get(
#             f"{OLLAMA_URL}/api/tags",
#             timeout=5
#         )

#         response.raise_for_status()

#         models = response.json().get("models", [])

#         installed_models = [
#             model.get("name")
#             for model in models
#         ]

#         model_available = any(
#             name == OLLAMA_MODEL
#             for name in installed_models
#         )

#         return jsonify({
#             "status": "connected",
#             "ollama": True,
#             "model": OLLAMA_MODEL,
#             "model_available": model_available,
#             "installed_models": installed_models
#         })

#     except requests.exceptions.RequestException as error:

#         return jsonify({
#             "status": "error",
#             "ollama": False,
#             "message": str(error)
#         }), 503


# # =========================================================
# # IMAGE VALIDATION
# # =========================================================

# def decode_image(image_data):

#     if not isinstance(image_data, str):
#         raise ValueError("Image data must be a Base64 string.")

#     # Accept both raw Base64 and data URL format.
#     if "," in image_data and image_data.startswith("data:"):
#         image_data = image_data.split(",", 1)[1]

#     image_data = re.sub(r"\s+", "", image_data)

#     try:
#         image_bytes = base64.b64decode(
#             image_data,
#             validate=True
#         )
#     except Exception:
#         raise ValueError("Invalid Base64 image.")

#     if len(image_bytes) > 4 * 1024 * 1024:
#         raise ValueError("Image size must be below 4 MB.")

#     try:

#         image = Image.open(io.BytesIO(image_bytes))

#         if image.format not in ["JPEG", "PNG", "WEBP"]:
#             raise ValueError("Only JPEG, PNG and WEBP images are supported.")

#         image.verify()

#     except (UnidentifiedImageError, OSError):
#         raise ValueError("Uploaded file is not a valid image.")

#     return base64.b64encode(image_bytes).decode("utf-8")


# # =========================================================
# # LIVE SIGN DETECTION
# # =========================================================

# @app.route("/api/translate", methods=["POST"])
# def translate_gesture():

#     try:

#         data = request.get_json(silent=True)

#         if not data:
#             return jsonify({
#                 "success": False,
#                 "error": "Invalid JSON request."
#             }), 400

#         image_data = data.get("image")

#         if not image_data:
#             return jsonify({
#                 "success": False,
#                 "error": "No image received."
#             }), 400

#         # Validate and encode image
#         encoded_image = decode_image(image_data)

#         # Optional context from frontend
#         context = data.get(
#             "context",
#             "Analyze the visible hand gesture."
#         )

#         if not isinstance(context, str):
#             context = "Analyze the visible hand gesture."

#         context = context[:500]

#         # =================================================
#         # OLLAMA VISION REQUEST
#         # =================================================

#         payload = {

#             "model": OLLAMA_MODEL,

#             "messages": [

#                 {
#                     "role": "system",
#                     "content": SYSTEM_PROMPT
#                 },

#                 {
#                     "role": "user",
#                     "content": context,
#                     "images": [encoded_image]
#                 }

#             ],

#             "stream": False,

#             "options": {
#                 "temperature": 0.1
#             }

#         }

#         response = requests.post(
#             f"{OLLAMA_URL}/api/chat",
#             json=payload,
#             timeout=(10, 120)
#         )

#         response.raise_for_status()

#         result = response.json()

#         ai_response = (
#             result.get("message", {}).get("content", "")
#         ).strip()

#         if not ai_response:

#             return jsonify({
#                 "success": False,
#                 "error": "AI returned an empty response."
#             }), 502

#         return jsonify({

#             "success": True,

#             "translation": ai_response,

#             "model": OLLAMA_MODEL,

#             "language": SIGN_LANGUAGE

#         })

#     except ValueError as error:

#         return jsonify({
#             "success": False,
#             "error": str(error)
#         }), 400

#     except requests.exceptions.Timeout:

#         return jsonify({
#             "success": False,
#             "error": "Ollama response timed out. Try again."
#         }), 504

#     except requests.exceptions.ConnectionError:

#         return jsonify({
#             "success": False,
#             "error": "Cannot connect to Ollama. Start Ollama first."
#         }), 503

#     except requests.exceptions.RequestException as error:

#         return jsonify({
#             "success": False,
#             "error": f"Ollama API error: {str(error)}"
#         }), 502

#     except Exception as error:

#         app.logger.exception("Gesture translation failed")

#         return jsonify({
#             "success": False,
#             "error": "Internal server error."
#         }), 500


# # =========================================================
# # RUN SERVER
# # =========================================================

# if __name__ == "__main__":

#     print("\n========================================")
#     print("       SIGNBRIDGEAI BACKEND")
#     print("========================================")

#     print("Backend: http://127.0.0.1:5000")
#     print("Ollama:", OLLAMA_URL)
#     print("AI Model:", OLLAMA_MODEL)
#     print("Language:", SIGN_LANGUAGE)

#     print("========================================\n")

#     app.run(
#         host="127.0.0.1",
#         port=5000,
#         debug=True
#     )
from flask import Flask, request, jsonify
from flask_cors import CORS

import requests
import base64
import os
import re
import io
import language_tool_python
import threading
from PIL import Image, UnidentifiedImageError
from pymongo import MongoClient

from routes.signspecialist1 import signspecialist_bp


# =========================================================
# APP CONFIGURATION
# =========================================================

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024
# =========================================================
# GRAMMAR ENGINE
# =========================================================

grammar_tool = None
grammar_lock = threading.Lock()


def get_grammar_tool():

    global grammar_tool

    if grammar_tool is None:

        with grammar_lock:

            if grammar_tool is None:

                app.logger.info("Starting LanguageTool engine...")

                grammar_tool = language_tool_python.LanguageTool(
                    "en-US"
                )

                app.logger.info("LanguageTool engine started.")

    return grammar_tool

# =========================================================
# MONGODB PRODUCTION CONFIGURATION
# =========================================================

MONGO_URI = os.getenv("MONGO_URI")

if not MONGO_URI:
    raise RuntimeError(
        "MONGO_URI environment variable is missing!"
    )

mongo_client = MongoClient(
    MONGO_URI,
    serverSelectionTimeoutMS=10000
)

# Database
db = mongo_client["sign_language"]

# =========================================================
# CORS CONFIGURATION
# =========================================================
# =========================================================
# CORS CONFIGURATION - PRODUCTION
# =========================================================

ALLOWED_ORIGINS = [
    "https://connectsignbridge.netlify.app",
    "http://127.0.0.1:5500",
    "http://localhost:5500",
    "http://127.0.0.1:5000",
    "http://localhost:5000"
]

extra_origins = os.getenv("FRONTEND_ORIGINS", "")

if extra_origins:
    ALLOWED_ORIGINS.extend([
        origin.strip().rstrip("/")
        for origin in extra_origins.split(",")
        if origin.strip()
    ])

CORS(
    app,
    resources={
        r"/api/*": {
            "origins": ALLOWED_ORIGINS,
            "methods": [
                "GET",
                "POST",
                "PUT",
                "DELETE",
                "OPTIONS"
            ],
            "allow_headers": [
                "Content-Type",
                "Authorization"
            ],
            "max_age": 86400
        }
    },
    supports_credentials=False
)

# =========================================================
# OLLAMA CONFIGURATION
# =========================================================

OLLAMA_URL = os.getenv(
    "OLLAMA_URL",
    "http://localhost:11434"
)

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "qwen2.5vl:7b"
)

SIGN_LANGUAGE = os.getenv(
    "SIGN_LANGUAGE",
    "ISL"
)


# =========================================================
# REGISTER BLUEPRINTS
# =========================================================

app.register_blueprint(signspecialist_bp)

# =========================================================
# AUTOMATIC SENTENCE GRAMMAR CORRECTION
# =========================================================

@app.route(
    "/api/signspecialist/complete-sentence",
    methods=["POST"]
)
def complete_sentence():

    try:

        data = request.get_json(silent=True) or {}

        text = str(data.get("text", "")).strip()

        if not text:
            return jsonify({
                "success": False,
                "error": "No sentence provided."
            }), 400

        if len(text) > 2000:
            return jsonify({
                "success": False,
                "error": "Sentence is too long."
            }), 400

        # Remove consecutive repeated words.
        words = text.split()

        cleaned_words = []

        for word in words:

            if (
                not cleaned_words
                or word.lower().strip(".,!?") !=
                cleaned_words[-1].lower().strip(".,!?")
            ):
                cleaned_words.append(word)

        cleaned_text = " ".join(cleaned_words)

        # Grammar correction.
        tool = get_grammar_tool()

        with grammar_lock:

            corrected = tool.correct(cleaned_text)

        corrected = corrected.strip()

        if corrected and corrected[-1] not in ".!?":
            corrected += "."

        return jsonify({
            "success": True,
            "original_sentence": cleaned_text,
            "corrected_sentence": corrected,
            "engine": "LanguageTool"
        }), 200

    except Exception as error:

        app.logger.exception("Grammar correction failed")

        return jsonify({
            "success": False,
            "error": "Grammar correction service unavailable."
        }), 500
# =========================================================
# ROOT ROUTE
# =========================================================

@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "success": True,
        "project": "SignBridgeAI",
        "status": "Backend is running",
        "service": "Flask API"
    })


# =========================================================
# HEALTH CHECK
# =========================================================

@app.route("/api/health", methods=["GET"])
def health():

    return jsonify({
        "success": True,
        "status": "online",
        "project": "SignBridgeAI"
    }), 200


# =========================================================
# OLLAMA HEALTH CHECK
# =========================================================

@app.route("/api/ollama/health", methods=["GET"])
def ollama_health():

    try:

        response = requests.get(
            f"{OLLAMA_URL}/api/tags",
            timeout=5
        )

        response.raise_for_status()

        return jsonify({
            "success": True,
            "ollama": "connected",
            "model": OLLAMA_MODEL
        }), 200

    except requests.RequestException as error:

        return jsonify({
            "success": False,
            "ollama": "disconnected",
            "error": str(error)
        }), 503


# =========================================================
# GLOBAL ERROR HANDLER
# =========================================================

@app.errorhandler(413)
def file_too_large(error):

    return jsonify({
        "success": False,
        "error": "Uploaded file is too large. Maximum size is 5 MB."
    }), 413


@app.errorhandler(404)
def not_found(error):

    return jsonify({
        "success": False,
        "error": "API route not found."
    }), 404


@app.errorhandler(500)
def internal_error(error):

    app.logger.exception("Internal server error")

    return jsonify({
        "success": False,
        "error": "Internal server error."
    }), 500


# =========================================================
# LOCAL DEVELOPMENT SERVER
# =========================================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.getenv("PORT", 5000)),
        debug=os.getenv("FLASK_DEBUG", "false").lower() == "true"
    )
