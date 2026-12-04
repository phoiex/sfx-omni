ONSET_MIN=0.80


def peak_cells(probabilities, valid):
    """Collapse a flat-topped maximum to its earlier central cell."""
    peaks = []
    size = len(probabilities)
    i = 0
    while i < size:
        if not valid[i] or probabilities[i] < ONSET_MIN:
            i += 1
            continue
        last = i
        while last + 1 < size and valid[last + 1] and probabilities[last + 1] == probabilities[i]:
            last += 1
        neighbours = [j for j in (i - 1, last + 1) if 0 <= j < size]
        if neighbours and all(valid[j] and probabilities[j] < probabilities[i] for j in neighbours):
            peaks.append((i + last) // 2)
        i = last + 1
    return tuple(sorted(peaks, key=lambda j: (-probabilities[j], j)))
