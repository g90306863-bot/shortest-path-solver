#!/usr/bin/env python3
"""Fast exact single-source shortest-path query solver."""

import heapq
import os
from pathlib import Path


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    input_files = list(Path(input_dir).glob("*.in"))
    if len(input_files) != 1:
        raise RuntimeError("/input must contain exactly one .in file")
    input_path = input_files[0]
    data = input_path.read_bytes().split()
    values = iter(map(int, data))
    n = next(values)
    m = next(values)
    q = next(values)

    edges = []
    degree = [0] * n
    for _ in range(m):
        u = next(values)
        v = next(values)
        w = next(values)
        edges.append((u, v, w))
        degree[u] += 1

    offsets = [0] * (n + 1)
    for node in range(n):
        offsets[node + 1] = offsets[node] + degree[node]
    to = [0] * m
    weight = [0] * m
    cursor = offsets[:-1].copy()
    for u, v, w in edges:
        pos = cursor[u]
        to[pos] = v
        weight[pos] = w
        cursor[u] = pos + 1
    del edges, degree, cursor

    queries = [(next(values), next(values)) for _ in range(q)]
    answers = [-1] * q
    pending_by_source = {}
    for i, (source, target) in enumerate(queries):
        if source == target:
            answers[i] = 0
        else:
            targets = pending_by_source.setdefault(source, {})
            targets.setdefault(target, []).append(i)

    if m:
        # Reuse these arrays across searches; a stamp distinguishes values from
        # the current source without clearing all N entries each time.
        inf = 1 << 200
        distances = [inf] * n
        seen = [0] * n
        stamp = 0
        heappush = heapq.heappush
        heappop = heapq.heappop
        for source, target_positions in pending_by_source.items():
            remaining = set(target_positions)
            remaining_count = len(remaining)
            stamp += 1
            distances[source] = 0
            seen[source] = stamp
            heap = [(0, source)]
            while heap and remaining_count:
                distance, node = heappop(heap)
                if seen[node] != stamp or distances[node] != distance:
                    continue
                if node in remaining:
                    remaining.remove(node)
                    remaining_count -= 1
                for edge in range(offsets[node], offsets[node + 1]):
                    neighbor = to[edge]
                    candidate = distance + weight[edge]
                    if seen[neighbor] != stamp or candidate < distances[neighbor]:
                        distances[neighbor] = candidate
                        seen[neighbor] = stamp
                        heappush(heap, (candidate, neighbor))
            for target, positions in target_positions.items():
                if seen[target] == stamp:
                    distance = distances[target]
                    for i in positions:
                        answers[i] = distance

    output_path = Path(output_dir) / (input_path.stem + ".out")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(map(str, answers)) + ("\n" if answers else ""), encoding="ascii")


if __name__ == "__main__":
    main()
