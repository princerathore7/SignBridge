from flask import Blueprint, request, jsonify, current_app
from pymongo import MongoClient, ASCENDING, ReturnDocument
from bson import ObjectId
from datetime import datetime, timezone
import math
import os
import time
import threading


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

MONGO_URI = os.getenv("MONGO_URI")

if not MONGO_URI:
    raise RuntimeError("MONGO_URI environment variable is missing!")

mongo_client = MongoClient(
    MONGO_URI,
    serverSelectionTimeoutMS=5000,
    connectTimeoutMS=5000,
    socketTimeoutMS=7000
)

database = mongo_client["signbridge"]
signs_collection = database["sign_specialist"]
history_collection = database["training_history"]


# ============================================================
# DATABASE INDEXES
# ============================================================
# Wrapped so a temporarily unreachable database does not crash the
# whole app at boot (important on Render cold starts).

try:
    signs_collection.create_index(
        [("sign_name", ASCENDING), ("language", ASCENDING)]
    )
    signs_collection.create_index([("specialist_id", ASCENDING)])
    history_collection.create_index([("created_at", ASCENDING)])
except Exception as index_error:  # pragma: no cover
    print(f"[signspecialist] Index creation skipped: {index_error}")


# ============================================================
# RECOGNITION / TRAINING CONFIGURATION
# ============================================================

DEFAULT_THRESHOLD = 55.0

MAX_TRAINING_FRAMES = 300
MAX_RECOGNITION_FRAMES = 300
MAX_FEATURES_PER_FRAME = 1000
MAX_MEANING_LENGTH = 500

# Where a training sample came from (shown in statistics / history).
ALLOWED_SOURCES = {"specialist_studio", "live_correction"}

MATCH_FRAME_COUNT = 28
DTW_BAND_WIDTH = 7

RECOGNITION_BUDGET_SECONDS = 1.8
MAX_SAMPLES_TO_COMPARE = 500
# Recognition cache: DB samples are loaded once and reused by requests.
RECOGNITION_CACHE_TTL_SECONDS = 15.0
COARSE_FRAME_COUNT = 8
COARSE_FEATURE_STRIDE = 4
FULL_DTW_TOP_CANDIDATES = 40
_cache_lock = threading.RLock()
_recognition_cache = {"loaded_at": 0.0, "language": None, "samples": []}

SIMILARITY_DISTANCE_SCALE = 5.0
MIN_TENTATIVE_SCORE = 0.0

# Optional allow-list. Example (Render env var):
#   ALLOWED_SPECIALIST_IDS=SPEC-ISL-101,SPEC-ISL-102
# If it is NOT set, any non-empty Specialist ID is accepted (old behaviour).
ALLOWED_SPECIALIST_IDS = {
    item.strip().upper()
    for item in os.getenv("ALLOWED_SPECIALIST_IDS", "").split(",")
    if item.strip()
}


# ============================================================
# COMMON HELPERS
# ============================================================

def current_time():
    return datetime.now(timezone.utc)


def serialize_document(document):
    document["_id"] = str(document["_id"])
    return document


def is_authorized_specialist(specialist_id):
    """True when no allow-list is configured, or the ID is in the allow-list."""
    if not ALLOWED_SPECIALIST_IDS:
        return True
    return str(specialist_id).strip().upper() in ALLOWED_SPECIALIST_IDS


def forbidden_response():
    return jsonify({
        "success": False,
        "error": "This Specialist ID is not authorized."
    }), 403


def clean_meaning(value):
    """Validates a meaning string and collapses extra whitespace."""
    if not isinstance(value, str):
        raise ValueError("Sign meaning is required.")

    cleaned = " ".join(value.split())

    if not cleaned:
        raise ValueError("Sign meaning is required.")

    return cleaned[:MAX_MEANING_LENGTH]


def validate_sequence(frames, maximum_frames=300):
    if not isinstance(frames, list):
        raise ValueError("Frames must be a list.")

    if len(frames) < 5:
        raise ValueError("At least 5 frames are required.")

    if len(frames) > maximum_frames:
        raise ValueError(f"Maximum {maximum_frames} frames allowed.")

    validated_frames = []
    expected_dimension = None

    for frame in frames:
        if not isinstance(frame, list):
            raise ValueError("Every frame must contain a landmark array.")

        if not frame:
            raise ValueError("Empty landmark frame received.")

        if len(frame) > MAX_FEATURES_PER_FRAME:
            raise ValueError("Too many landmark values in one frame.")

        if expected_dimension is None:
            expected_dimension = len(frame)
        elif len(frame) != expected_dimension:
            raise ValueError(
                "All frames must have the same feature dimensions."
            )

        validated_frame = []

        for value in frame:
            if isinstance(value, bool):
                raise ValueError("Boolean values are not valid landmarks.")

            try:
                number = float(value)
            except (TypeError, ValueError):
                raise ValueError("Invalid landmark value.")

            if not math.isfinite(number):
                raise ValueError("Landmark values must be finite.")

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

    meaning = clean_meaning(meaning)

    if not isinstance(specialist_id, str) or not specialist_id.strip():
        raise ValueError("Specialist ID is required.")

    if not isinstance(language, str) or not language.strip():
        raise ValueError("Invalid language.")

    return {
        "sign_name": " ".join(sign_name.split()).upper()[:100],
        "meaning": meaning,
        "specialist_id": specialist_id.strip()[:100],
        "language": language.strip().upper()[:30]
    }


# ============================================================
# SEQUENCE PRE-PROCESSING
# ============================================================

def resample_sequence(sequence, target_count=MATCH_FRAME_COUNT):
    """
    Evenly samples a gesture sequence to a compact, fixed number of frames.
    Landmark coordinates are NOT shifted or centered, so hand positioning
    remains part of the comparison.
    """
    if len(sequence) <= target_count:
        return sequence

    last_index = len(sequence) - 1
    sampled = []

    for index in range(target_count):
        position = (index * last_index) / (target_count - 1)
        left = int(position)
        right = min(left + 1, last_index)
        fraction = position - left

        if left == right:
            sampled.append(sequence[left])
            continue

        frame = [
            a + ((b - a) * fraction)
            for a, b in zip(sequence[left], sequence[right])
        ]
        sampled.append(frame)

    return sampled


# ============================================================
# DISTANCE / DYNAMIC TIME WARPING
# ============================================================

def euclidean_distance(frame_a, frame_b):
    if len(frame_a) != len(frame_b):
        return float("inf")

    if not frame_a:
        return float("inf")

    total = 0.0
    for a, b in zip(frame_a, frame_b):
        difference = a - b
        total += difference * difference

    return math.sqrt(total / len(frame_a))


def dtw_distance(sequence_a, sequence_b, band_width=DTW_BAND_WIDTH):
    """
    Banded Dynamic Time Warping.
    The band keeps the comparison fast and allows small speed differences.
    """
    if not sequence_a or not sequence_b:
        return float("inf")

    if len(sequence_a[0]) != len(sequence_b[0]):
        return float("inf")

    n = len(sequence_a)
    m = len(sequence_b)

    previous = [float("inf")] * (m + 1)
    previous[0] = 0.0

    for i in range(1, n + 1):
        current = [float("inf")] * (m + 1)

        expected_j = int((i / n) * m)
        start_j = max(1, expected_j - band_width)
        end_j = min(m, expected_j + band_width)

        start_j = min(start_j, max(1, i - band_width))
        end_j = max(end_j, min(m, i + band_width))

        for j in range(start_j, end_j + 1):
            cost = euclidean_distance(
                sequence_a[i - 1],
                sequence_b[j - 1]
            )

            current[j] = cost + min(
                previous[j],
                current[j - 1],
                previous[j - 1]
            )

        previous = current

    result = previous[m]
    if not math.isfinite(result):
        return float("inf")

    return result / max(n, m)


def calculate_similarity(distance):
    """
    Heuristic similarity score from 0 to 100.
    It should be treated as a matching score, not true model accuracy.
    """
    if not math.isfinite(distance):
        return 0.0

    similarity = 100.0 * math.exp(
        -SIMILARITY_DISTANCE_SCALE * distance
    )

    return round(max(0.0, min(100.0, similarity)), 2)


# ============================================================
# IN-MEMORY RECOGNITION CACHE + TWO-STAGE MATCHING
# ============================================================

def invalidate_recognition_cache():
    """Force the next recognition request to reload trained samples."""
    with _cache_lock:
        _recognition_cache["loaded_at"] = 0.0
        _recognition_cache["samples"] = []
        _recognition_cache["language"] = None


def _compact_frame(frame, stride=COARSE_FEATURE_STRIDE):
    # Keep a representative subset for inexpensive candidate ranking.
    return frame[::stride]


def _coarse_sequence(sequence, target_count=COARSE_FRAME_COUNT):
    sampled = resample_sequence(sequence, target_count)
    return [_compact_frame(frame) for frame in sampled]


def _load_language_samples(language):
    now = time.monotonic()
    with _cache_lock:
        fresh = (
            _recognition_cache["language"] == language
            and _recognition_cache["samples"]
            and now - _recognition_cache["loaded_at"] < RECOGNITION_CACHE_TTL_SECONDS
        )
        if fresh:
            return _recognition_cache["samples"]

        cursor = signs_collection.find(
            {"language": language, "samples": {"$exists": True, "$ne": []}},
            {"sign_name": 1, "meaning": 1, "language": 1, "samples.frames": 1}
        )
        cached = []
        for sign in cursor:
            sign_id = str(sign["_id"])
            for sample in sign.get("samples", []):
                frames = sample.get("frames") or []
                if len(frames) < 5 or not frames[0]:
                    continue
                try:
                    # Stored values are already validated at training time.
                    reference = resample_sequence(frames)
                    if not reference or len(reference[0]) != len(reference[-1]):
                        continue
                    cached.append({
                        "sign_id": sign_id,
                        "sign_name": sign.get("sign_name", "UNKNOWN"),
                        "meaning": sign.get("meaning") or sign.get("sign_name", ""),
                        "reference": reference,
                        "coarse": _coarse_sequence(reference)
                    })
                except (TypeError, ValueError, IndexError):
                    continue

        _recognition_cache["language"] = language
        _recognition_cache["samples"] = cached
        _recognition_cache["loaded_at"] = time.monotonic()
        return cached


def _coarse_distance(sequence_a, sequence_b):
    """Fast aligned distance over 8 frames and every fourth feature."""
    if not sequence_a or not sequence_b:
        return float("inf")
    count = min(len(sequence_a), len(sequence_b))
    distances = []
    for i in range(count):
        a, b = sequence_a[i], sequence_b[i]
        if len(a) != len(b) or not a:
            return float("inf")
        total = 0.0
        for av, bv in zip(a, b):
            delta = av - bv
            total += delta * delta
        distances.append(math.sqrt(total / len(a)))
    return sum(distances) / len(distances)


# ============================================================
# HEALTH CHECK
# ============================================================

@signspecialist_bp.route("/health", methods=["GET"])
def specialist_health():
    try:
        mongo_client.admin.command("ping")

        return jsonify({
            "success": True,
            "mongodb": "connected",
            "database": "signbridge",
            "collection": "sign_specialist",
            "recognition_engine": "fast_banded_dtw",
            "default_threshold": DEFAULT_THRESHOLD
        }), 200

    except Exception as error:
        current_app.logger.exception("Sign specialist health check failed")

        return jsonify({
            "success": False,
            "mongodb": "disconnected",
            "error": str(error)
        }), 503


# ============================================================
# TRAIN NEW SIGN / ADD ANOTHER TRAINING SAMPLE
# ============================================================

@signspecialist_bp.route("/train", methods=["POST"])
def train_sign():
    try:
        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            return jsonify({
                "success": False,
                "error": "Invalid JSON request."
            }), 400

        metadata = validate_metadata(data)

        if not is_authorized_specialist(metadata["specialist_id"]):
            return forbidden_response()

        frames = validate_sequence(
            data.get("frames"),
            MAX_TRAINING_FRAMES
        )

        # "create_only" is used by the live page's "Create New Sign" button:
        # it must never silently overwrite an existing sign's meaning.
        create_only = data.get("create_only") is True

        source = data.get("source")
        if source not in ALLOWED_SOURCES:
            source = "specialist_studio"

        corrected_from_id = data.get("corrected_from_sign_id")
        corrected_from_name = data.get("corrected_from_sign_name")
        corrected_from_id = (
            corrected_from_id.strip()[:100]
            if isinstance(corrected_from_id, str) else ""
        )
        corrected_from_name = (
            corrected_from_name.strip()[:100]
            if isinstance(corrected_from_name, str) else ""
        )

        sample = {
            "frames": frames,
            "frame_count": len(frames),
            "feature_count": len(frames[0]),
            "trainer_id": metadata["specialist_id"],
            "source": source,
            "created_at": current_time()
        }

        if corrected_from_id or corrected_from_name:
            sample["corrected_from"] = {
                "sign_id": corrected_from_id,
                "sign_name": corrected_from_name
            }

        existing_sign = signs_collection.find_one({
            "sign_name": metadata["sign_name"],
            "language": metadata["language"]
        })

        # Trainer Engine: create_only prevents accidental sample addition.
        if existing_sign and data.get("create_only") is True:
            return jsonify({
                "success": False,
                "existing_sign_id": str(existing_sign["_id"]),
                "existing_sign_name": existing_sign.get("sign_name", ""),
                "existing_meaning": existing_sign.get("meaning", ""),
                "error": "A sign with this name already exists."
            }), 409
        if existing_sign:
            signs_collection.update_one(
                {"_id": existing_sign["_id"]},
                {
                    "$push": {"samples": sample},
                    "$set": {
                        "meaning": metadata["meaning"],
                        "updated_at": current_time()
                    },
                    "$inc": {"total_samples": 1}
                }
            )

            sign_id = str(existing_sign["_id"])
            action = "sample_added"
            total_samples = int(existing_sign.get("total_samples", 0)) + 1

        else:
            document = {
                **metadata,
                "samples": [sample],
                "total_samples": 1,
                "created_at": current_time(),
                "updated_at": current_time()
            }

            result = signs_collection.insert_one(document)
            sign_id = str(result.inserted_id)
            action = "new_sign_created"
            total_samples = 1

        history_collection.insert_one({
            "sign_id": sign_id,
            "sign_name": metadata["sign_name"],
            "meaning": metadata["meaning"],
            "specialist_id": metadata["specialist_id"],
            "action": action,
            "source": source,
            "corrected_from_sign_id": corrected_from_id,
            "corrected_from_sign_name": corrected_from_name,
            "frame_count": len(frames),
            "created_at": current_time()
        })

        invalidate_recognition_cache()

        return jsonify({
            "success": True,
            "message": "Sign training sample saved successfully.",
            "sign_id": sign_id,
            "sign_name": metadata["sign_name"],
            "meaning": metadata["meaning"],
            "total_frames": len(frames),
            "total_samples": total_samples,
            "language": metadata["language"],
            "source": source,
            "action": action
        }), 201

    except ValueError as error:
        return jsonify({
            "success": False,
            "error": str(error)
        }), 400

    except Exception:
        current_app.logger.exception("Sign training failed")

        return jsonify({
            "success": False,
            "error": "Unable to save training data."
        }), 500


# ============================================================
# GET ALL TRAINED SIGNS
# ============================================================

@signspecialist_bp.route("/signs", methods=["GET"])
def get_all_signs():
    try:
        signs = list(
            signs_collection.find({}, {"samples": 0}).sort(
                "sign_name", ASCENDING
            )
        )

        for sign in signs:
            serialize_document(sign)

        return jsonify({
            "success": True,
            "total": len(signs),
            "signs": signs
        }), 200

    except Exception:
        current_app.logger.exception("Unable to fetch trained signs")

        return jsonify({
            "success": False,
            "error": "Unable to fetch signs."
        }), 500


# ============================================================
# GET SPECIFIC SIGN
# ============================================================

@signspecialist_bp.route("/sign/<sign_id>", methods=["GET"])
def get_sign(sign_id):
    try:
        if not ObjectId.is_valid(sign_id):
            return jsonify({
                "success": False,
                "error": "Invalid sign ID."
            }), 400

        sign = signs_collection.find_one({"_id": ObjectId(sign_id)})

        if not sign:
            return jsonify({
                "success": False,
                "error": "Sign not found."
            }), 404

        serialize_document(sign)

        return jsonify({
            "success": True,
            "sign": sign
        }), 200

    except Exception:
        current_app.logger.exception("Unable to fetch sign")

        return jsonify({
            "success": False,
            "error": "Unable to fetch sign."
        }), 500


# ============================================================
# EDIT / CORRECT THE MEANING OF A TRAINED SIGN  (NEW)
# ============================================================

@signspecialist_bp.route("/sign/<sign_id>/meaning", methods=["PATCH", "PUT"])
def update_sign_meaning(sign_id):
    try:
        if not ObjectId.is_valid(sign_id):
            return jsonify({
                "success": False,
                "error": "Invalid sign ID."
            }), 400

        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            return jsonify({
                "success": False,
                "error": "Invalid JSON request."
            }), 400

        specialist_id = data.get("specialist_id")

        if not isinstance(specialist_id, str) or not specialist_id.strip():
            return jsonify({
                "success": False,
                "error": "Specialist ID is required."
            }), 400

        specialist_id = specialist_id.strip()[:100]

        if not is_authorized_specialist(specialist_id):
            return forbidden_response()

        new_meaning = clean_meaning(data.get("meaning"))

        # Atomically update and get the document as it was BEFORE the change.
        previous = signs_collection.find_one_and_update(
            {"_id": ObjectId(sign_id)},
            {
                "$set": {
                    "meaning": new_meaning,
                    "meaning_updated_by": specialist_id,
                    "updated_at": current_time()
                }
            },
            projection={"meaning": 1, "sign_name": 1, "language": 1},
            return_document=ReturnDocument.BEFORE
        )

        if not previous:
            return jsonify({
                "success": False,
                "error": "Sign not found."
            }), 404

        invalidate_recognition_cache()

        history_collection.insert_one({
            "sign_id": sign_id,
            "sign_name": previous.get("sign_name", ""),
            "specialist_id": specialist_id,
            "action": "meaning_edited",
            "old_meaning": previous.get("meaning", ""),
            "new_meaning": new_meaning,
            "created_at": current_time()
        })

        return jsonify({
            "success": True,
            "message": "Meaning updated successfully.",
            "sign_id": sign_id,
            "sign_name": previous.get("sign_name", ""),
            "language": previous.get("language", ""),
            "old_meaning": previous.get("meaning", ""),
            "meaning": new_meaning
        }), 200

    except ValueError as error:
        return jsonify({
            "success": False,
            "error": str(error)
        }), 400

    except Exception:
        current_app.logger.exception("Meaning update failed")

        return jsonify({
            "success": False,
            "error": "Unable to update meaning."
        }), 500


# ============================================================
# FAST LIVE GESTURE RECOGNITION
# ============================================================

@signspecialist_bp.route("/recognize", methods=["POST"])
def recognize_sign():
    started_at = time.monotonic()

    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"success": False, "error": "Invalid JSON request."}), 400

        frames = validate_sequence(data.get("frames"), MAX_RECOGNITION_FRAMES)
        language = data.get("language", "ISL")
        if not isinstance(language, str) or not language.strip():
            return jsonify({"success": False, "error": "Invalid language."}), 400
        language = language.strip().upper()

        try:
            threshold = float(data.get("threshold", DEFAULT_THRESHOLD))
        except (TypeError, ValueError):
            return jsonify({"success": False, "error": "Invalid threshold."}), 400
        if not 0 <= threshold <= 100:
            return jsonify({"success": False, "error": "Threshold must be between 0 and 100."}), 400

        live_sequence = resample_sequence(frames)
        live_dimension = len(live_sequence[0])
        cached_samples = _load_language_samples(language)

        # Stage 1: very cheap feature-subset ranking. This avoids DTW against
        # every saved sample when the database grows.
        live_coarse = _coarse_sequence(live_sequence)
        ranked = []
        compatible_samples = 0
        for item in cached_samples:
            reference = item["reference"]
            if not reference or len(reference[0]) != live_dimension:
                continue
            compatible_samples += 1
            coarse_distance = _coarse_distance(live_coarse, item["coarse"])
            if math.isfinite(coarse_distance):
                ranked.append((coarse_distance, item))

        ranked.sort(key=lambda pair: pair[0])
        shortlist = ranked[:FULL_DTW_TOP_CANDIDATES]

        # Stage 2: detailed banded DTW only for the strongest candidates.
        best_by_sign = {}
        compared_samples = 0
        for _, item in shortlist:
            distance = dtw_distance(live_sequence, item["reference"])
            similarity = calculate_similarity(distance)
            compared_samples += 1
            candidate = {
                "sign_id": item["sign_id"],
                "sign_name": item["sign_name"],
                "meaning": item["meaning"],
                "similarity": similarity,
                "distance": round(distance, 6)
            }
            old = best_by_sign.get(item["sign_id"])
            if old is None or similarity > old["similarity"]:
                best_by_sign[item["sign_id"]] = candidate

        elapsed_ms = round((time.monotonic() - started_at) * 1000, 2)
        best_matches = sorted(
            best_by_sign.values(),
            key=lambda item: item["similarity"],
            reverse=True
        )
        alternatives = best_matches[1:4]

        if not best_matches:
            return jsonify({
                "success": True,
                "recognized": False,
                "status": "no_match",
                "message": "No compatible trained sign found.",
                "response": None,
                "sign": None,
                "best_candidate": None,
                "alternatives": [],
                "threshold": threshold,
                "compared_samples": compared_samples,
                "compatible_samples": compatible_samples,
                "processing_time_ms": elapsed_ms,
                "cache_used": True
            }), 200

        best_match = best_matches[0]
        accepted = best_match["similarity"] >= threshold
        status = "recognized" if accepted else "low_confidence"

        return jsonify({
            "success": True,
            "recognized": accepted,
            "tentative": not accepted,
            "status": status,
            "message": "Sign recognized." if accepted else "Closest trained candidate found; confidence is below threshold.",
            # Keep sign populated for frontend compatibility; `recognized`
            # remains the authoritative acceptance flag.
            "sign": best_match if accepted else None,
            "best_candidate": best_match,
            "alternatives": alternatives,
            "response": best_match["meaning"] if accepted else None,
            "threshold": threshold,
            "compared_samples": compared_samples,
            "compatible_samples": compatible_samples,
            "total_cached_samples": len(cached_samples),
            "processing_time_ms": elapsed_ms,
            "cache_used": True,
            "score_note": "Similarity is a heuristic landmark-sequence score, not a statistically calibrated probability."
        }), 200

    except ValueError as error:
        return jsonify({"success": False, "error": str(error)}), 400
    except Exception:
        current_app.logger.exception("Sign recognition failed")
        return jsonify({"success": False, "error": "Recognition failed."}), 500


# ============================================================
# TRAINING HISTORY
# ============================================================

@signspecialist_bp.route("/history", methods=["GET"])
def training_history():
    try:
        specialist_id = request.args.get("specialist_id")
        query = {}

        if specialist_id:
            query["specialist_id"] = specialist_id

        history = list(
            history_collection.find(query).sort(
                "created_at", -1
            ).limit(100)
        )

        for item in history:
            serialize_document(item)

        return jsonify({
            "success": True,
            "total": len(history),
            "history": history
        }), 200

    except Exception:
        current_app.logger.exception("Unable to fetch training history")

        return jsonify({
            "success": False,
            "error": "Unable to fetch history."
        }), 500


# ============================================================
# DELETE TRAINED SIGN
# ============================================================
# Both URLs are accepted: /sign/<id> (original) and /signs/<id>
# (the URL the SignSpecialist page calls), so delete works from both.

@signspecialist_bp.route("/sign/<sign_id>", methods=["DELETE"])
@signspecialist_bp.route("/signs/<sign_id>", methods=["DELETE"])
def delete_sign(sign_id):
    try:
        if not ObjectId.is_valid(sign_id):
            return jsonify({
                "success": False,
                "error": "Invalid sign ID."
            }), 400

        data = request.get_json(silent=True) or {}
        specialist_id = data.get("specialist_id")

        if (
            not isinstance(specialist_id, str)
            or not specialist_id.strip()
        ):
            return jsonify({
                "success": False,
                "error": "Specialist ID is required."
            }), 400

        specialist_id = specialist_id.strip()[:100]

        if not is_authorized_specialist(specialist_id):
            return forbidden_response()

        sign = signs_collection.find_one(
            {"_id": ObjectId(sign_id)},
            {"sign_name": 1, "meaning": 1}
        )

        if not sign:
            return jsonify({
                "success": False,
                "error": "Sign not found."
            }), 404

        history_collection.insert_one({
            "sign_id": sign_id,
            "sign_name": sign.get("sign_name", ""),
            "meaning": sign.get("meaning", ""),
            "specialist_id": specialist_id,
            "action": "sign_deleted",
            "created_at": current_time()
        })

        signs_collection.delete_one({"_id": ObjectId(sign_id)})
        invalidate_recognition_cache()

        return jsonify({
            "success": True,
            "message": "Trained sign deleted successfully."
        }), 200

    except Exception:
        current_app.logger.exception("Sign deletion failed")

        return jsonify({
            "success": False,
            "error": "Unable to delete sign."
        }), 500


# ============================================================
# SPECIALIST TRAINING STATISTICS
# ============================================================

@signspecialist_bp.route("/training-stats", methods=["GET"])
def specialist_training_stats():

    try:
        specialist_id = request.args.get("specialist_id")

        if not specialist_id:
            return jsonify({
                "success": False,
                "error": "Specialist ID is required."
            }), 400

        specialist_id = specialist_id.strip()

        # Only fetch the lightweight fields needed for statistics.
        all_signs = list(signs_collection.find(
            {"samples.trainer_id": specialist_id},
            {
                "sign_name": 1,
                "meaning": 1,
                "language": 1,
                "samples.trainer_id": 1,
                "samples.frame_count": 1,
                "samples.feature_count": 1,
                "samples.created_at": 1,
                "samples.source": 1
            }
        ))

        total_samples = 0
        total_frames = 0
        total_features = 0
        total_signs = 0
        total_live_corrections = 0

        contributed_signs = []

        for sign in all_signs:

            samples = sign.get("samples", [])

            specialist_samples = [
                sample for sample in samples
                if sample.get("trainer_id") == specialist_id
            ]

            if not specialist_samples:
                continue

            sign_samples = len(specialist_samples)

            sign_frames = sum(
                sample.get("frame_count", 0)
                for sample in specialist_samples
            )

            sign_features = sum(
                sample.get("feature_count", 0)
                for sample in specialist_samples
            )

            sign_live = sum(
                1 for sample in specialist_samples
                if sample.get("source") == "live_correction"
            )

            total_samples += sign_samples
            total_frames += sign_frames
            total_features += sign_features
            total_live_corrections += sign_live
            total_signs += 1

            contributed_signs.append({
                "sign_id": str(sign["_id"]),
                "sign_name": sign.get("sign_name", ""),
                "meaning": sign.get("meaning", ""),
                "language": sign.get("language", ""),

                "samples_contributed": sign_samples,
                "live_corrections": sign_live,
                "frames_contributed": sign_frames,
                "features_contributed": sign_features,

                "samples": [
                    {
                        "frame_count": sample.get("frame_count", 0),
                        "feature_count": sample.get("feature_count", 0),
                        "created_at": sample.get("created_at")
                    }
                    for sample in specialist_samples
                ]
            })

        return jsonify({

            "success": True,

            "specialist_id": specialist_id,

            "statistics": {
                "total_signs_contributed": total_signs,
                "total_live_corrections": total_live_corrections,
                "total_samples_contributed": total_samples,
                "total_frames_contributed": total_frames,
                "total_features_contributed": total_features
            },

            "contributions": contributed_signs

        }), 200

    except Exception:

        current_app.logger.exception(
            "Specialist training statistics failed"
        )

        return jsonify({
            "success": False,
            "error": "Unable to fetch training statistics."
        }), 500


# ============================================================
# SPECIALIST CONTRIBUTED DATA
# ============================================================

@signspecialist_bp.route("/specialist-data", methods=["GET"])
def get_specialist_training_data():

    try:

        specialist_id = request.args.get("specialist_id")

        if not specialist_id:
            return jsonify({
                "success": False,
                "error": "Specialist ID is required."
            }), 400

        specialist_id = specialist_id.strip()

        signs = list(signs_collection.find(
            {"samples.trainer_id": specialist_id}
        ))

        contributed_data = []

        for sign in signs:

            samples = sign.get("samples", [])

            for index, sample in enumerate(samples):

                if sample.get("trainer_id") != specialist_id:
                    continue

                contributed_data.append({

                    "sign_id": str(sign["_id"]),

                    "sign_name": sign.get("sign_name", ""),
                    "meaning": sign.get("meaning", ""),
                    "language": sign.get("language", ""),

                    "sample_index": index,

                    "frame_count": sample.get("frame_count", 0),
                    "feature_count": sample.get("feature_count", 0),

                    # Actual MediaPipe landmark vectors
                    "frames": sample.get("frames", []),

                    "created_at": sample.get("created_at")

                })

        return jsonify({

            "success": True,

            "specialist_id": specialist_id,

            "total_records": len(contributed_data),

            "data": contributed_data

        }), 200

    except Exception:

        current_app.logger.exception(
            "Unable to fetch specialist contributed data"
        )

        return jsonify({
            "success": False,
            "error": "Unable to fetch specialist data."
        }), 500


# ============================================================
# DELETE SPECIALIST CONTRIBUTED TRAINING DATA
# ============================================================

@signspecialist_bp.route("/specialist-data", methods=["DELETE"])
def delete_specialist_training_data():

    try:

        data = request.get_json(silent=True) or {}

        specialist_id = data.get("specialist_id")

        if (
            not isinstance(specialist_id, str)
            or not specialist_id.strip()
        ):

            return jsonify({
                "success": False,
                "error": "Specialist ID is required."
            }), 400

        specialist_id = specialist_id.strip()

        if not is_authorized_specialist(specialist_id):
            return forbidden_response()

        signs = list(signs_collection.find(
            {"samples.trainer_id": specialist_id}
        ))

        deleted_samples = 0
        deleted_frames = 0
        affected_signs = []

        for sign in signs:

            samples = sign.get("samples", [])

            specialist_samples = [
                sample for sample in samples
                if sample.get("trainer_id") == specialist_id
            ]

            if not specialist_samples:
                continue

            remaining_samples = [
                sample for sample in samples
                if sample.get("trainer_id") != specialist_id
            ]

            sample_count = len(specialist_samples)

            frame_count = sum(
                sample.get("frame_count", 0)
                for sample in specialist_samples
            )

            history_collection.insert_one({

                "sign_id": str(sign["_id"]),

                "sign_name": sign.get("sign_name", ""),
                "meaning": sign.get("meaning", ""),

                "specialist_id": specialist_id,

                "action": "specialist_training_data_deleted",

                "deleted_samples": sample_count,
                "deleted_frames": frame_count,

                "created_at": current_time()

            })

            deleted_samples += sample_count
            deleted_frames += frame_count

            affected_signs.append({

                "sign_id": str(sign["_id"]),
                "sign_name": sign.get("sign_name", ""),

                "deleted_samples": sample_count,
                "deleted_frames": frame_count,

                "remaining_samples": len(remaining_samples)

            })

            if remaining_samples:

                signs_collection.update_one(

                    {"_id": sign["_id"]},

                    {
                        "$set": {
                            "samples": remaining_samples,
                            "total_samples": len(remaining_samples),
                            "updated_at": current_time()
                        }
                    }

                )

            else:

                signs_collection.delete_one({
                    "_id": sign["_id"]
                })

        invalidate_recognition_cache()

        return jsonify({

            "success": True,

            "message": "Specialist training data deleted successfully.",

            "specialist_id": specialist_id,

            "deleted_statistics": {

                "total_deleted_samples": deleted_samples,
                "total_deleted_frames": deleted_frames,
                "affected_signs": len(affected_signs)

            },

            "affected_signs": affected_signs

        }), 200

    except Exception:

        current_app.logger.exception(
            "Specialist training data deletion failed"
        )

        return jsonify({
            "success": False,
            "error": "Unable to delete specialist training data."
        }), 500


# ============================================================
# ALL SPECIALISTS TRAINING ANALYTICS
# ============================================================

@signspecialist_bp.route("/training-stats/all", methods=["GET"])
def all_specialists_training_stats():

    try:

        # Lightweight projection: no landmark frames are loaded.
        signs = list(signs_collection.find(
            {},
            {
                "samples.trainer_id": 1,
                "samples.frame_count": 1,
                "samples.feature_count": 1
            }
        ))

        specialists = {}

        for sign in signs:

            samples = sign.get("samples", [])

            for sample in samples:

                specialist_id = sample.get("trainer_id")

                if not specialist_id:
                    continue

                if specialist_id not in specialists:

                    specialists[specialist_id] = {

                        "specialist_id": specialist_id,

                        "total_signs": set(),

                        "total_samples": 0,
                        "total_frames": 0,
                        "total_features": 0

                    }

                specialist = specialists[specialist_id]

                specialist["total_signs"].add(
                    str(sign["_id"])
                )

                specialist["total_samples"] += 1

                specialist["total_frames"] += sample.get(
                    "frame_count", 0
                )

                specialist["total_features"] += sample.get(
                    "feature_count", 0
                )

        result = []

        for specialist in specialists.values():

            specialist["total_signs"] = len(
                specialist["total_signs"]
            )

            result.append(specialist)

        result.sort(
            key=lambda x: x["total_samples"],
            reverse=True
        )

        return jsonify({

            "success": True,

            "total_specialists": len(result),

            "overall": {

                "total_signs": len(signs),

                "total_samples": sum(
                    x["total_samples"] for x in result
                ),

                "total_frames": sum(
                    x["total_frames"] for x in result
                ),

                "total_features": sum(
                    x["total_features"] for x in result
                )

            },

            "specialists": result

        }), 200

    except Exception:

        current_app.logger.exception(
            "All specialist analytics failed"
        )

        return jsonify({

            "success": False,

            "error": "Unable to fetch specialist analytics."

        }), 500
