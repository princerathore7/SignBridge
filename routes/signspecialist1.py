from flask import Blueprint, request, jsonify
from pymongo import MongoClient, ASCENDING
from bson import ObjectId
from datetime import datetime, timezone
import math
import os


# ============================================================
# BLUEPRINT
# ============================================================

signspecialist_bp = Blueprint(
    "signspecialist_bp",
    __name__,
    url_prefix="/api/signspecialist"
)


# ============================================================
# MONGODB CONFIGURATION
# ============================================================

MONGO_URI = os.getenv(
    "MONGO_URI",
    "mongodb://localhost:27017/"
)

mongo_client = MongoClient(
    MONGO_URI,
    serverSelectionTimeoutMS=5000
)

database = mongo_client["signbridge"]

signs_collection = database["sign_specialist"]

history_collection = database["training_history"]


# ============================================================
# DATABASE INDEXES
# ============================================================

signs_collection.create_index(
    [("sign_name", ASCENDING)]
)

signs_collection.create_index(
    [("specialist_id", ASCENDING)]
)

history_collection.create_index(
    [("created_at", ASCENDING)]
)


# ============================================================
# CONFIGURATION
# ============================================================

DEFAULT_THRESHOLD = 0.80

MAX_TRAINING_FRAMES = 300

MAX_RECOGNITION_FRAMES = 300

MAX_FEATURES_PER_FRAME = 1000


# ============================================================
# HELPERS
# ============================================================

def current_time():

    return datetime.now(timezone.utc)


def serialize_document(document):

    document["_id"] = str(document["_id"])

    return document


def validate_sequence(frames, maximum_frames=300):

    if not isinstance(frames, list):

        raise ValueError(
            "Frames must be a list."
        )

    if len(frames) < 5:

        raise ValueError(
            "At least 5 frames are required."
        )

    if len(frames) > maximum_frames:

        raise ValueError(
            f"Maximum {maximum_frames} frames allowed."
        )

    validated_frames = []

    expected_dimension = None

    for frame in frames:

        if not isinstance(frame, list):

            raise ValueError(
                "Every frame must contain a landmark array."
            )

        if not frame:

            raise ValueError(
                "Empty landmark frame received."
            )

        if len(frame) > MAX_FEATURES_PER_FRAME:

            raise ValueError(
                "Too many landmark values in one frame."
            )

        if expected_dimension is None:

            expected_dimension = len(frame)

        elif len(frame) != expected_dimension:

            raise ValueError(
                "All frames must have the same feature dimensions."
            )

        validated_frame = []

        for value in frame:

            if isinstance(value, bool):

                raise ValueError(
                    "Boolean values are not valid landmarks."
                )

            try:

                number = float(value)

            except (TypeError, ValueError):

                raise ValueError(
                    "Invalid landmark value."
                )

            if not math.isfinite(number):

                raise ValueError(
                    "Landmark values must be finite."
                )

            validated_frame.append(number)

        validated_frames.append(validated_frame)

    return validated_frames


def validate_metadata(data):

    sign_name = data.get("sign_name")

    meaning = data.get("meaning")

    specialist_id = data.get("specialist_id")

    language = data.get("language", "ISL")

    if not isinstance(sign_name, str) or not sign_name.strip():

        raise ValueError("Sign name is required.")

    if not isinstance(meaning, str) or not meaning.strip():

        raise ValueError("Sign meaning is required.")

    if not isinstance(specialist_id, str) or not specialist_id.strip():

        raise ValueError("Specialist ID is required.")

    if not isinstance(language, str):

        raise ValueError("Invalid language.")

    return {
        "sign_name": sign_name.strip().upper()[:100],
        "meaning": meaning.strip()[:500],
        "specialist_id": specialist_id.strip()[:100],
        "language": language.strip().upper()[:30]
    }


# ============================================================
# DISTANCE CALCULATION
# ============================================================

def euclidean_distance(frame_a, frame_b):

    if len(frame_a) != len(frame_b):

        raise ValueError(
            "Landmark dimensions do not match."
        )

    total = 0

    for a, b in zip(frame_a, frame_b):

        total += (a - b) ** 2

    return math.sqrt(total / len(frame_a))


# ============================================================
# DYNAMIC TIME WARPING
# ============================================================

def dtw_distance(sequence_a, sequence_b):

    if not sequence_a or not sequence_b:

        return float("inf")

    previous = [
        float("inf")
    ] * (len(sequence_b) + 1)

    previous[0] = 0

    for frame_a in sequence_a:

        current = [
            float("inf")
        ] * (len(sequence_b) + 1)

        for j, frame_b in enumerate(sequence_b, start=1):

            cost = euclidean_distance(
                frame_a,
                frame_b
            )

            current[j] = cost + min(
                previous[j],
                current[j - 1],
                previous[j - 1]
            )

        previous = current

    return previous[-1] / (
        len(sequence_a) + len(sequence_b)
    )


# ============================================================
# SIMILARITY SCORE
# ============================================================

def calculate_similarity(distance):

    # This is a heuristic score, not calibrated accuracy.

    similarity = 100 * math.exp(
        -distance
    )

    return round(
        max(0, min(100, similarity)),
        2
    )


# ============================================================
# HEALTH CHECK
# ============================================================

@signspecialist_bp.route(
    "/health",
    methods=["GET"]
)
def specialist_health():

    try:

        mongo_client.admin.command("ping")

        return jsonify({
            "success": True,
            "mongodb": "connected",
            "database": "signbridge",
            "collection": "sign_specialist"
        })

    except Exception as error:

        return jsonify({
            "success": False,
            "mongodb": "disconnected",
            "error": str(error)
        }), 503


# ============================================================
# TRAIN NEW SIGN
# ============================================================

@signspecialist_bp.route(
    "/train",
    methods=["POST"]
)
def train_sign():

    try:

        data = request.get_json(silent=True)

        if not isinstance(data, dict):

            return jsonify({
                "success": False,
                "error": "Invalid JSON request."
            }), 400

        metadata = validate_metadata(data)

        frames = validate_sequence(
            data.get("frames"),
            MAX_TRAINING_FRAMES
        )

        sample = {
            "frames": frames,
            "frame_count": len(frames),
            "feature_count": len(frames[0]),
            "trainer_id": metadata["specialist_id"],
            "created_at": current_time()
        }

        existing_sign = signs_collection.find_one({
            "sign_name": metadata["sign_name"],
            "language": metadata["language"]
        })

        if existing_sign:

            # Add another recording of the same sign.

            result = signs_collection.update_one(
                {
                    "_id": existing_sign["_id"]
                },
                {
                    "$push": {
                        "samples": sample
                    },
                    "$set": {
                        "meaning": metadata["meaning"],
                        "updated_at": current_time()
                    },
                    "$inc": {
                        "total_samples": 1
                    }
                }
            )

            sign_id = str(existing_sign["_id"])

            action = "sample_added"

        else:

            document = {
                **metadata,

                "samples": [
                    sample
                ],

                "total_samples": 1,

                "created_at": current_time(),

                "updated_at": current_time()
            }

            result = signs_collection.insert_one(
                document
            )

            sign_id = str(result.inserted_id)

            action = "new_sign_created"

        history_collection.insert_one({

            "sign_id": sign_id,

            "sign_name": metadata["sign_name"],

            "meaning": metadata["meaning"],

            "specialist_id": metadata["specialist_id"],

            "action": action,

            "frame_count": len(frames),

            "created_at": current_time()

        })

        return jsonify({

            "success": True,

            "message": "Sign training sample saved successfully.",

            "sign_id": sign_id,

            "sign_name": metadata["sign_name"],

            "meaning": metadata["meaning"],

            "total_frames": len(frames),

            "action": action

        }), 201

    except ValueError as error:

        return jsonify({
            "success": False,
            "error": str(error)
        }), 400

    except Exception:

        signspecialist_bp.logger.exception(
            "Sign training failed"
        )

        return jsonify({
            "success": False,
            "error": "Unable to save training data."
        }), 500


# ============================================================
# GET ALL TRAINED SIGNS
# ============================================================

@signspecialist_bp.route(
    "/signs",
    methods=["GET"]
)
def get_all_signs():

    try:

        signs = list(
            signs_collection.find(
                {},
                {
                    "samples": 0
                }
            ).sort(
                "sign_name",
                ASCENDING
            )
        )

        for sign in signs:

            serialize_document(sign)

        return jsonify({

            "success": True,

            "total": len(signs),

            "signs": signs

        })

    except Exception:

        return jsonify({
            "success": False,
            "error": "Unable to fetch signs."
        }), 500


# ============================================================
# GET SPECIFIC SIGN
# ============================================================

@signspecialist_bp.route(
    "/sign/<sign_id>",
    methods=["GET"]
)
def get_sign(sign_id):

    try:

        if not ObjectId.is_valid(sign_id):

            return jsonify({
                "success": False,
                "error": "Invalid sign ID."
            }), 400

        sign = signs_collection.find_one({

            "_id": ObjectId(sign_id)

        })

        if not sign:

            return jsonify({
                "success": False,
                "error": "Sign not found."
            }), 404

        serialize_document(sign)

        return jsonify({

            "success": True,

            "sign": sign

        })

    except Exception:

        return jsonify({
            "success": False,
            "error": "Unable to fetch sign."
        }), 500


# ============================================================
# RECOGNIZE LIVE GESTURE
# ============================================================

@signspecialist_bp.route(
    "/recognize",
    methods=["POST"]
)
def recognize_sign():

    try:

        data = request.get_json(silent=True)

        if not isinstance(data, dict):

            return jsonify({
                "success": False,
                "error": "Invalid JSON request."
            }), 400

        frames = validate_sequence(
            data.get("frames"),
            MAX_RECOGNITION_FRAMES
        )

        language = data.get(
            "language",
            "ISL"
        )

        threshold = data.get(
            "threshold",
            DEFAULT_THRESHOLD * 100
        )

        try:

            threshold = float(threshold)

        except (TypeError, ValueError):

            return jsonify({
                "success": False,
                "error": "Invalid threshold."
            }), 400

        if not 0 <= threshold <= 100:

            return jsonify({
                "success": False,
                "error": "Threshold must be between 0 and 100."
            }), 400

        trained_signs = signs_collection.find({

            "language": language,

            "samples": {
                "$exists": True,
                "$ne": []
            }

        })

        best_match = None

        for sign in trained_signs:

            for sample in sign.get("samples", []):

                reference_frames = sample.get(
                    "frames",
                    []
                )

                if not reference_frames:

                    continue

                if len(reference_frames[0]) != len(frames[0]):

                    continue

                distance = dtw_distance(
                    frames,
                    reference_frames
                )

                similarity = calculate_similarity(
                    distance
                )

                if (
                    best_match is None
                    or similarity > best_match["similarity"]
                ):

                    best_match = {

                        "sign_id": str(sign["_id"]),

                        "sign_name": sign["sign_name"],

                        "meaning": sign["meaning"],

                        "similarity": similarity,

                        "distance": round(distance, 6)

                    }

        if not best_match:

            return jsonify({

                "success": True,

                "recognized": False,

                "message": "No compatible trained sign found."

            })

        if best_match["similarity"] < threshold:

            return jsonify({

                "success": True,

                "recognized": False,

                "message": "Sign not recognized.",

                "best_candidate": best_match,

                "required_threshold": threshold

            })

        return jsonify({

            "success": True,

            "recognized": True,

            "sign": best_match,

            "response": best_match["meaning"],

            "threshold": threshold

        })

    except ValueError as error:

        return jsonify({
            "success": False,
            "error": str(error)
        }), 400

    except Exception:

        signspecialist_bp.logger.exception(
            "Sign recognition failed"
        )

        return jsonify({
            "success": False,
            "error": "Recognition failed."
        }), 500


# ============================================================
# TRAINING HISTORY
# ============================================================

@signspecialist_bp.route(
    "/history",
    methods=["GET"]
)
def training_history():

    try:

        specialist_id = request.args.get(
            "specialist_id"
        )

        query = {}

        if specialist_id:

            query["specialist_id"] = specialist_id

        history = list(

            history_collection.find(
                query
            ).sort(
                "created_at",
                -1
            ).limit(100)

        )

        for item in history:

            serialize_document(item)

        return jsonify({

            "success": True,

            "total": len(history),

            "history": history

        })

    except Exception:

        return jsonify({
            "success": False,
            "error": "Unable to fetch history."
        }), 500


# ============================================================
# DELETE TRAINED SIGN
# ============================================================

@signspecialist_bp.route(
    "/sign/<sign_id>",
    methods=["DELETE"]
)
def delete_sign(sign_id):

    try:

        if not ObjectId.is_valid(sign_id):

            return jsonify({
                "success": False,
                "error": "Invalid sign ID."
            }), 400

        data = request.get_json(silent=True) or {}

        specialist_id = data.get(
            "specialist_id"
        )

        if not isinstance(specialist_id, str) or not specialist_id.strip():

            return jsonify({
                "success": False,
                "error": "Specialist ID is required."
            }), 400

        sign = signs_collection.find_one({

            "_id": ObjectId(sign_id)

        })

        if not sign:

            return jsonify({
                "success": False,
                "error": "Sign not found."
            }), 404

        # Record deletion in audit history.

        history_collection.insert_one({

            "sign_id": sign_id,

            "sign_name": sign["sign_name"],

            "specialist_id": specialist_id,

            "action": "sign_deleted",

            "created_at": current_time()

        })

        signs_collection.delete_one({

            "_id": ObjectId(sign_id)

        })

        return jsonify({

            "success": True,

            "message": "Trained sign deleted successfully."

        })

    except Exception:

        signspecialist_bp.logger.exception(
            "Sign deletion failed"
        )

        return jsonify({
            "success": False,
            "error": "Unable to delete sign."
        }), 500