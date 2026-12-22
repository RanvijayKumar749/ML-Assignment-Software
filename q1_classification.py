# q1_classification.py
def calculate_classification(actual, predicted, classes=None):
    if len(actual) != len(predicted):
        raise ValueError("Actual and Predicted lists must have the same length.")
    if classes is None:
        classes = sorted(set(actual) | set(predicted))

    correct = sum(a == p for a, p in zip(actual, predicted))
    accuracy = correct / len(actual) if actual else 0

    results = {}
    for c in classes:
        tp = sum(a == c and p == c for a, p in zip(actual, predicted))
        fp = sum(a != c and p == c for a, p in zip(actual, predicted))
        fn = sum(a == c and p != c for a, p in zip(actual, predicted))
        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        results[c] = {"TP": tp, "FP": fp, "FN": fn,
                      "Precision": precision, "Recall": recall}
    return accuracy, results
