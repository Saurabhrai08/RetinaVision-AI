"""Exploratory measurements on the 256 by 256 vessel mask."""

import math

import numpy as np
from scipy import ndimage


def skeletonize(mask):
    """Thin the mask with the two Zhang–Suen deletion passes."""
    image = np.pad(mask.astype(np.uint8), 1)
    center = image[1:-1, 1:-1]
    neighbors = [
        image[:-2, 1:-1], image[:-2, 2:], image[1:-1, 2:], image[2:, 2:],
        image[2:, 1:-1], image[2:, :-2], image[1:-1, :-2], image[:-2, :-2],
    ]
    while True:
        changed = False
        for first, second in (((0, 2, 4), (2, 4, 6)), ((0, 2, 6), (0, 4, 6))):
            count = sum(neighbors)
            transitions = sum((a == 0) & (b == 1) for a, b in zip(neighbors, neighbors[1:] + neighbors[:1]))
            delete = (center == 1) & (count >= 2) & (count <= 6) & (transitions == 1)
            for a, b, c in (first, second):
                delete &= (neighbors[a] * neighbors[b] * neighbors[c]) == 0
            changed |= bool(delete.any())
            center[delete] = 0
        if not changed:
            return center.astype(bool)


def measure_mask(mask):
    skeleton = skeletonize(mask)
    pixels = {tuple(map(int, point)) for point in np.argwhere(skeleton)}
    if not pixels:
        return skeleton, {"calibre": None, "tortuosity": None, "junctions": 0, "segments": 0}

    graph = {}
    for y, x in pixels:
        neighbors = []
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            neighbor = (y + dy, x + dx)
            if neighbor not in pixels:
                continue
            if dy and dx and ((y + dy, x) in pixels or (y, x + dx) in pixels):
                continue
            neighbors.append(neighbor)
        graph[y, x] = neighbors

    junction_mask = np.zeros_like(skeleton)
    for point, neighbors in graph.items():
        junction_mask[point] = len(neighbors) >= 3
    _, junctions = ndimage.label(junction_mask, structure=np.ones((3, 3)))

    visited = set()
    ratios = []
    for start, neighbors in graph.items():
        if len(neighbors) == 2:
            continue
        for current in neighbors:
            previous = start
            length = 0.0
            while (previous, current) not in visited:
                visited.update(((previous, current), (current, previous)))
                length += math.dist(previous, current)
                if len(graph[current]) != 2:
                    chord = math.dist(start, current)
                    if chord >= 3:
                        ratios.append(length / chord)
                    break
                previous, current = current, next(node for node in graph[current] if node != previous)

    distance = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    return skeleton, {
        "calibre": float(2 * distance[skeleton].mean()),
        "tortuosity": float(np.mean(ratios)) if ratios else None,
        "junctions": int(junctions),
        "segments": len(ratios),
    }
