"""Select initial per-head reader widths from calibration errors."""
import argparse
import heapq
import json
import math
from decimal import Decimal
from pathlib import Path

# D128 on HY is a whole-layer fallback in the runtime.
WIDTHS = {'hy': (32, 64, 96), 'lingbot': (32, 64, 96, 128), 'mg': (64, 128)}


def errors(values, count, path):
    if not isinstance(values, list) or len(values) != count or any(
        type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in values
    ):
        raise ValueError(f'Expected {count} finite nonnegative head errors in {path}')
    return values


def load_scores(root, model, layers, heads, widths):
    if model == 'mg':
        path = root / 'fit_d64/fit_report.json'
        report = json.loads(path.read_text())
        scores = []
        for layer in range(layers):
            # final contains relative L2 per held-out call, batch element and head.
            calls = report[str(layer)]['final']
            if not calls or any(not call for call in calls):
                raise ValueError(f'Missing held-out errors for layer {layer}')
            rows = [errors(row, heads, path) for call in calls for row in call]
            scores.extend([[max(column) ** 2, 0.0] for column in zip(*rows)])
        return scores

    suffix = 'projected_head_errors' if model == 'lingbot' else 'head_errors'
    scores = []
    for layer in range(layers):
        candidates = []
        for width in widths:
            path = root / f'fit_d{width}' / f'layer_{layer:02d}_{suffix}.json'
            candidates.append(errors(json.loads(path.read_text()), heads, path))
        scores.extend(zip(*candidates))
    return scores


def global_allocation(scores, widths, budget):
    # With just two widths (MG), this ranks heads by the error saved by D128.
    indices = [0] * len(scores)
    remaining = budget - len(scores) * widths[0]
    queue = []

    def offer(head, current):
        for larger in range(current + 1, len(widths)):
            gain = scores[head][current] - scores[head][larger]
            cost = widths[larger] - widths[current]
            if gain > 0:
                heapq.heappush(queue, (-gain / cost, head, current, larger))

    for head in range(len(scores)):
        offer(head, 0)
    while queue and remaining >= widths[1] - widths[0]:
        _, head, current, larger = heapq.heappop(queue)
        cost = widths[larger] - widths[current]
        if indices[head] == current and cost <= remaining:
            remaining -= cost
            indices[head] = larger
            offer(head, larger)
    return [widths[i] for i in indices]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('hy', 'mg', 'lingbot'), required=True)
    parser.add_argument('--fit-root', type=Path, required=True)
    parser.add_argument('--mean-width', type=float, required=True,
                        help='Maximum average channels per head')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    settings = Path(__file__).resolve().parents[1] / 'configs/paper_settings.json'
    model = json.loads(settings.read_text())['models'][args.model]
    layers, heads = model['layers'], model['heads']
    widths = WIDTHS[args.model]
    if not widths[0] <= args.mean_width <= widths[-1]:
        parser.error(f'--mean-width must be between {widths[0]} and {widths[-1]}')
    scores = load_scores(args.fit_root, args.model, layers, heads, widths)
    budget = int(Decimal(str(args.mean_width)) * len(scores))
    selected = global_allocation(scores, widths, budget)
    dims = {str(i): selected[i * heads:(i + 1) * heads] for i in range(layers)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        stream.write(json.dumps(dims, indent=2) + '\n')
    realized = sum(map(sum, dims.values())) / (layers * heads)
    print(f'{args.output}: mean width {realized:.2f} across {layers * heads} heads')


if __name__ == '__main__':
    main()
