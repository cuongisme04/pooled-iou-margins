"""Deterministic integer segmentation counts. No source images or model outputs."""
from hashlib import sha256

N, K = 128, 19
PIXELS = 512 * 256
# Relative size when present and probability (percent) of nonzero ground truth.
SIZE = (320, 220, 125, 100, 70, 45, 33, 28, 22, 18, 15, 13, 12, 10, 9, 8, 7, 6, 5)
PRESENT = (100, 100, 96, 97, 95, 92, 89, 85, 80, 75, 68, 60, 52, 45, 40, 33, 27, 22, 16)


def draw(limit, *key):
    """Map the specified counter to [0, limit) using one SHA-256 digest."""
    data = "/".join(map(str, ("synthetic-19", *key))).encode("ascii")
    return int.from_bytes(sha256(data).digest()[:8], "big") % limit


def allocate(total, weights):
    """Largest remainder apportionment. Ties favour lower class numbers."""
    mass = sum(weights)
    result = [total * x // mass for x in weights]
    order = sorted(range(len(weights)), key=lambda j: -(total * weights[j] % mass))
    for j in order[:total - sum(result)]:
        result[j] += 1
    return result


def image(i):
    # Two models see exactly the same ground truth, with a long tail of rare classes.
    mass = [size * (45 + draw(111, i, j, "size"))
            if draw(100, i, j, "present") < prob else 0
            for j, (size, prob) in enumerate(zip(SIZE, PRESENT, strict=True))]
    counts = allocate(PIXELS, mass)
    # Shared image and class difficulty produce correlated errors. Contrasts vary
    # across both images and classes. Rates are in units of 1/10000.
    difficult = draw(1001, i, "difficulty") - 500
    shift = draw(201, i, "shift") - 100
    matrices = [[], []]
    for j, count in enumerate(counts):
        common = 1200 + 55*j + difficult + draw(501, i, j, "difficulty") - 250
        contrast = 57 + shift + draw(761, i, j, "shift") - 380
        for model, rate in enumerate((common - contrast, common + contrast)):
            mistakes = count * max(100, min(rate, 5000)) // 10000
            # Most confusions go to nearby categories. Further errors favour
            # common categories. Small model-specific changes affect both unions.
            targets = [
                0 if j == k else
                (SIZE[k] + {1: 900, 2: 240}.get(abs(j-k), 0)) *
                (85 + draw(31, i, j, k, model, "target"))
                for k in range(K)
            ]
            row = allocate(mistakes, targets)
            row[j] = count - mistakes
            matrices[model].append(row)
    return matrices
