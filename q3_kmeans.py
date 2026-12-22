# q3_kmeans.py
import math

def distance(a, b):
    return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)

def centroid(points):
    return (sum(p[0] for p in points)/len(points),
            sum(p[1] for p in points)/len(points))

def kmeans(points, c1, c2, max_iter=100):
    history = []
    for _ in range(max_iter):
        clusters = {1: [], 2: []}
        assignments = {}
        for name, p in points.items():
            d1, d2 = distance(p,c1), distance(p,c2)
            k = 1 if d1 <= d2 else 2
            clusters[k].append(p)
            assignments[name] = k

        new_c1 = centroid(clusters[1])
        new_c2 = centroid(clusters[2])
        history.append((dict(assignments), new_c1, new_c2))

        if new_c1 == c1 and new_c2 == c2:
            break
        c1, c2 = new_c1, new_c2
    return history, c1, c2

def personalized_centroids(reg_no):
    s = str(reg_no).strip()
    if len(s) < 2 or not s[-2:].isdigit():
        raise ValueError("Registration number must end in two digits.")
    x, y = int(s[-2]), int(s[-1])
    return (2+x, 8-y), (9-x, 3+y), x, y
