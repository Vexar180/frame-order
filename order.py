"""Recover a plausible video sequence from visual continuity between PNG frames."""
import os
import sys
from pathlib import Path

# Small matrix products take longer with a large pool of BLAS workers.
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from PIL import Image


from rife.thumbnails import remember


def describe(path):
    with Image.open(path) as image:
        rows = credit_rows(image)
        original = image.convert("RGB")
        remember(path, original)
        thumb = original.resize((32, 24), Image.Resampling.BOX)
    rgb = np.asarray(thumb, dtype=np.float32) / 255
    coarse = rgb.reshape(6, 4, 8, 4, 3).mean(axis=(1, 3))
    gray = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    # Preserve layout and moving edges while reducing sensitivity to compression.
    features = [coarse, gray, np.diff(gray, axis=0), np.diff(gray, axis=1)]
    weights = [0.55, 0.30, 0.075, 0.075]
    return np.concatenate([x.ravel() * np.float32((w / x.size) ** 0.5)
                           for x, w in zip(features, weights)]), gray.mean(), rows


def recover(features):
    """Join nearby endpoints first, without closing a cycle or branching."""
    count = len(features)
    if count < 2:
        return list(range(count))
    norms = np.einsum("ij,ij->i", features, features)
    neighbors = [[] for _ in range(count)]
    parent = list(range(count))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    # Recompute candidates only among free endpoints after each merge pass.
    # This avoids allocating an all-pairs distance matrix for a long video.
    components = count
    while components > 1:
        ends = np.array([i for i, links in enumerate(neighbors) if len(links) < 2])
        groups = np.array([root(i) for i in ends])
        samples = features[ends]
        candidates = []
        k = min(8, len(ends) - 1)
        for offset in range(0, len(ends), 64):
            block = ends[offset:offset + 64]
            distances = norms[block, None] + norms[ends] - 2 * (features[block] @ samples.T)
            distances[groups[offset:offset + len(block), None] == groups] = np.inf
            nearest = np.argpartition(distances, k - 1, axis=1)[:, :k]
            for row, indices in enumerate(nearest):
                for col in indices:
                    cost = distances[row, col]
                    if np.isfinite(cost):
                        a, b = sorted((int(block[row]), int(ends[col])))
                        candidates.append((cost, a, b))
        for _, a, b in sorted(candidates):
            if len(neighbors[a]) == 2 or len(neighbors[b]) == 2:
                continue
            left, right = root(a), root(b)
            if left != right:
                neighbors[a].append(b)
                neighbors[b].append(a)
                parent[right] = left
                components -= 1
    current = next(i for i, links in enumerate(neighbors) if len(links) == 1)
    order = []
    previous = None
    while current is not None:
        order.append(current)
        previous, current = current, next((j for j in neighbors[current] if j != previous), None)
    return refine_path(features, order)


def refine_path(features, order):
    """Undo short greedy misjoins when reversing a segment lowers path length."""
    # Only boundary links change when a segment is reversed. Include free ends.
    for _ in range(3):
        changed = False
        for start in range(len(order) - 1):
            ends = np.arange(start + 1, min(start + 48, len(order)))
            segment_ends = features[[order[i] for i in ends]]
            first = features[order[start]]
            gain = np.zeros(len(ends))
            if start:
                left = features[order[start - 1]]
                gain += np.linalg.norm(left - first) - np.linalg.norm(segment_ends - left, axis=1)
            inside = ends < len(order) - 1
            right = features[[order[i + 1] for i in ends[inside]]]
            gain[inside] += (np.linalg.norm(segment_ends[inside] - right, axis=1)
                             - np.linalg.norm(first - right, axis=1))
            best = int(np.argmax(gain))
            if gain[best] > 1e-7:
                stop = ends[best] + 1
                order[start:stop] = reversed(order[start:stop])
                changed = True
        if not changed:
            break
    return order


def credit_rows(image):
    """Summarize horizontal text layout in eight columns for each image row."""
    gray = image.convert("L")
    gray.thumbnail((320, 192), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.float32)
    bright = np.mean(pixels > 96)
    width = (gray.width // 8) * 8
    if width == 0 or gray.height < 24 or not 0.003 <= bright <= 0.25:
        return None
    if np.mean(pixels < 48) < 0.75:
        return None
    ink = np.maximum(pixels[:, :width] - 48, 0)
    return ink.reshape(gray.height, 8, -1).mean(axis=2)


def scroll_vote(previous, current):
    """Estimate vertical translation between two sparse, bright-on-dark frames."""
    if previous is None or current is None:
        return 0
    height = len(previous)
    pad = min(10, height // 6)
    center = previous[pad:-pad]
    errors = [
        np.mean(np.abs(center - current[pad + shift:height - pad + shift]))
        for shift in range(-pad, pad + 1)
    ]
    best = int(np.argmin(errors))
    if best == pad or errors[pad] < 0.15 or errors[best] > 0.45 * errors[pad]:
        return 0
    return 1 if best < pad else -1


def scroll_direction(profiles, order):
    """Prefer upward playback only when enough transitions agree on the motion."""
    votes = [scroll_vote(profiles[a], profiles[b]) for a, b in zip(order, order[1:])]
    evidence = sum(abs(vote) for vote in votes)
    total = sum(votes)
    if evidence >= max(4, 0.30 * len(votes)) and abs(total) >= 0.8 * evidence:
        return 1 if total > 0 else -1
    return 0


def main(directory):
    paths = sorted(p for p in Path(directory).iterdir() if p.is_file() and p.suffix.lower() == ".png")
    if not paths:
        return
    features, light, profiles = zip(*(describe(p) for p in paths))
    order = recover(np.stack(features))
    # Outside scrolling sequences, retain the original endpoint brightness rule.
    direction = scroll_direction(profiles, order)
    if direction < 0 or (direction == 0 and light[order[0]] > light[order[-1]]):
        order.reverse()
    for i in order:
        print(paths[i].name)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/frames")
