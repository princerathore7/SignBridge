# """
# Hand-focused sign matcher.

# MongoDB ka raw data (318 values per frame) change nahi hota; features yahin
# recognition ke time banaye jaate hain, isliye dobara training zaroori nahi.

# Frame layout (frontend extractFeatures ke hisaab se):
#   0..131   pose  (33 x [x, y, z, visibility])
#   132..191 face  (20 x [x, y, z])
#   192..254 left hand  (21 x [x, y, z])
#   255..317 right hand (21 x [x, y, z])
# """
import threading

import numpy as np

FEATURE_COUNT = 318
TARGET_FRAMES = 32
BAND = 8

# Tuning values: apne data par evaluate_signs.py chala kar adjust karein.
MAX_DISTANCE = 0.45   # isse door = koi trained sign nahi
MIN_MARGIN = 0.12     # best aur second sign ke beech kam se kam 12% ka fark
SCORE_SCALE = 0.60

W_SHAPE = 0.65        # ungliyon ka shape
W_PLACE = 0.35        # haath kahan hai (chehre / seene ke paas) aur movement


def prepare(frames):
    """Raw frames -> (shape[T,2,21,3], place[T,2,2], present[T,2]) ya None."""
    raw = np.asarray(frames, dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] != FEATURE_COUNT or len(raw) == 0:
        return None

    hands = raw[:, 192:].reshape(len(raw), 2, 21, 3)
    present = np.any(hands != 0, axis=(2, 3))
    keep = present.any(axis=1)
    if keep.sum() < 3:
        return None
    hands, present = hands[keep], present[keep]

    wrist = hands[:, :, :1, :]
    shape = hands - wrist
    # Hand size = sabse door wale point ka average, taaki camera distance ka asar na ho
    size = np.linalg.norm(shape[..., :2], axis=-1).max(axis=-1)
    shape = shape / np.maximum(size, 1e-3)[..., None, None]
    shape[..., 2] *= 0.3  # MediaPipe ki depth (z) noisy hoti hai
    place = wrist[:, :, 0, :2].copy()

    shape[~present] = 0
    place[~present] = 0

    # Har sequence ko same length par laao
    pos = np.linspace(0, len(shape) - 1, TARGET_FRAMES)
    low = np.floor(pos).astype(int)
    high = np.ceil(pos).astype(int)
    near = np.rint(pos).astype(int)
    frac = (pos - low).astype(np.float32)
    present_out = present[near]

    def blend(values):
        f = frac.reshape((-1,) + (1,) * (values.ndim - 1))
        mixed = values[low] * (1 - f) + values[high] * f
        # ek taraf haath missing ho to zero ke saath mix mat karo
        both = (present[low] & present[high]).reshape(
            present_out.shape + (1,) * (values.ndim - 2))
        return np.where(both, mixed, values[near])

    return blend(shape), blend(place), present_out


def distance(a, b):
    """Banded DTW. Kam value = zyada milta-julta."""
    shape_a, place_a, has_a = a
    shape_b, place_b, has_b = b

    shape_cost = np.linalg.norm(
        shape_a[:, None] - shape_b[None], axis=-1).mean(axis=-1)      # n,m,2
    place_cost = np.linalg.norm(place_a[:, None] - place_b[None], axis=-1)
    both = has_a[:, None] & has_b[None]
    either = has_a[:, None] | has_b[None]
    # dono me haath hai to compare; sirf ek me hai to penalty 1.0
    per_hand = np.where(
        both, W_SHAPE * shape_cost + W_PLACE * place_cost,
        np.where(either, 1.0, 0.0))
    cost = (per_hand.sum(axis=-1) / np.maximum(either.sum(axis=-1), 1)).tolist()

    inf = float("inf")
    n = len(cost)
    prev = [0.0] + [inf] * n
    steps_prev = [0] * (n + 1)
    for i in range(1, n + 1):
        cur = [inf] * (n + 1)
        steps = [0] * (n + 1)
        row = cost[i - 1]
        for j in range(max(1, i - BAND), min(n, i + BAND) + 1):
            best, count = prev[j - 1], steps_prev[j - 1]
            if prev[j] < best:
                best, count = prev[j], steps_prev[j]
            if cur[j - 1] < best:
                best, count = cur[j - 1], steps[j - 1]
            cur[j] = best + row[j - 1]
            steps[j] = count + 1
        prev, steps_prev = cur, steps
    return prev[n] / steps_prev[n]


def rank(live, library, skip=None):
    """Har SIGN ka ek score: uske 2 sabse kareeb samples ka average."""
    ranked = []
    for sign in library:
        found = sorted(
            distance(live, sample) for sample in sign["samples"]
            if sample is not skip)[:2]
        if found:
            ranked.append((sum(found) / len(found), sign))
    ranked.sort(key=lambda item: item[0])
    return ranked


def similarity(d):
    return round(float(100 * np.exp(-((d / SCORE_SCALE) ** 2))), 2)


def is_confident(ranked, threshold):
    if not ranked:
        return False
    best = ranked[0][0]
    if best > MAX_DISTANCE or similarity(best) < threshold:
        return False
    if len(ranked) > 1 and ranked[1][0] < best * (1 + MIN_MARGIN):
        return False
    return True


def load_library(collection, language):
    library = []
    cursor = collection.find(
        {"language": language, "samples.0": {"$exists": True}},
        {"sign_name": 1, "meaning": 1, "samples.frames": 1})
    for doc in cursor:
        samples = [prepare(s.get("frames") or []) for s in doc["samples"]]
        samples = [s for s in samples if s is not None]
        if samples:
            library.append({
                "sign_id": str(doc["_id"]),
                "sign_name": doc.get("sign_name", "UNKNOWN"),
                "meaning": doc.get("meaning") or doc.get("sign_name", ""),
                "samples": samples,
            })
    return library


_cache = {}
_lock = threading.Lock()


def get_library(collection, language):
    """Memory cache; data add/edit/delete hote hi apne aap reload."""
    stamp = next(collection.aggregate([
        {"$match": {"language": language}},
        {"$group": {"_id": None, "count": {"$sum": 1},
                    "latest": {"$max": "$updated_at"}}},
    ]), None)
    key = (stamp["count"], stamp["latest"]) if stamp else (0, None)
    with _lock:
        if language not in _cache or _cache[language][0] != key:
            _cache[language] = (key, load_library(collection, language))
        return _cache[language][1]
