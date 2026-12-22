# q4_information_gain.py
import math
from collections import Counter

def entropy(labels):
    n = len(labels)
    if n == 0:
        return 0
    counts = Counter(labels)
    return -sum((c/n)*math.log2(c/n) for c in counts.values())

def information_gain(rows, attr_index, target_index=-1):
    base = entropy([r[target_index] for r in rows])
    groups = {}
    for r in rows:
        groups.setdefault(r[attr_index], []).append(r[target_index])
    weighted = sum(len(v)/len(rows)*entropy(v) for v in groups.values())
    return base-weighted

def all_information_gains(rows, attributes, target_index=-1):
    return {name: information_gain(rows, i, target_index)
            for i, name in enumerate(attributes)}

def naive_bayes(rows, features, target_index=-1):
    classes = sorted(set(r[target_index] for r in rows))
    scores = {}
    for cls in classes:
        subset = [r for r in rows if r[target_index] == cls]
        score = len(subset)/len(rows)
        for i, value in enumerate(features):
            count = sum(r[i] == value for r in subset)
            score *= count/len(subset) if subset else 0
        scores[cls] = score
    return scores, max(scores, key=scores.get)
