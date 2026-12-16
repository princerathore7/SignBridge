# """
# Aapke asli data par accuracy check (sirf read karta hai).
# Har sample ko chhupa kar baaki data se pehchanne ki koshish karta hai.

#   set MONGO_URI=...        (PowerShell: $env:MONGO_URI="...")
#   python routes/evaluate_signs.py ISL
# """
import os
import sys
from collections import Counter

from pymongo import MongoClient

import sign_matcher as m

language = (sys.argv[1] if len(sys.argv) > 1 else "ISL").upper()
collection = MongoClient(os.environ["MONGO_URI"])["signbridge"]["sign_specialist"]
library = m.load_library(collection, language)

total = correct = accepted = accepted_correct = 0
mistakes = Counter()
same, other = [], []  # MAX_DISTANCE tune karne ke liye

for sign in library:
    print(f'{sign["sign_name"]}: {len(sign["samples"])} usable samples')
    if len(sign["samples"]) < 2:
        continue  # ek hi sample ho to test nahi ho sakta
    for sample in sign["samples"]:
        ranked = m.rank(sample, library, skip=sample)
        guess = ranked[0][1]["sign_name"]
        ok = guess == sign["sign_name"]
        for d, candidate in ranked:
            if candidate is sign:
                same.append(d)
                break
        other.append(next((d for d, c in ranked if c is not sign), float("inf")))
        total += 1
        correct += ok
        if m.is_confident(ranked, 55):
            accepted += 1
            accepted_correct += ok
        if not ok:
            mistakes[(sign["sign_name"], guess)] += 1

if not total:
    sys.exit("Test ke liye har sign ke kam se kam 2 samples chahiye.")
print(f"\nTop-1 accuracy: {correct}/{total} = {100 * correct / total:.1f}%")
print(f"Accept kiye: {accepted}/{total}; unme sahi: {accepted_correct}/{accepted}")
print(f"Sahi sign ka distance (90% isse kam): {m.np.percentile(same, 90):.3f}")
print(f"Galat sign ka distance (10% isse kam): {m.np.percentile(other, 10):.3f}")
print("MAX_DISTANCE in dono ke beech rakhein.\n")
for (real, guess), count in mistakes.most_common(15):
    print(f"  {real} -> {guess} samjha ({count} baar)")