from flask import Flask, request, jsonify
from flask_cors import CORS

import requests
import base64
import os
import re
import io

from PIL import Image, UnidentifiedImageError
from pymongo import MongoClient

from routes.signspecialist import signspecialist_bp


# =========================================================
# APP CONFIGURATION
# =========================================================

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024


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
# CORS CONFIGURATION - PRODUCTION
# =========================================================
# NOTE: "PATCH" is required for the new "Edit Meaning" feature,
# otherwise the browser blocks the request at the preflight step.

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
                "PATCH",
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
# GLOBAL ERROR HANDLERS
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


@app.errorhandler(405)
def method_not_allowed(error):

    return jsonify({
        "success": False,
        "error": "HTTP method not allowed for this route."
    }), 405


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
