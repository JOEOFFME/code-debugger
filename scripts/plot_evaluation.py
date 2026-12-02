"""Create a confusion-matrix SVG from actual evaluation JSON, with no fake metrics.

Usage: python -m scripts.plot_evaluation --input reports/ml_evaluation.json
"""
import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape


def render_confusion_matrix(results):
    matrix = results["confusion_matrix"]
    names = results["labels"]
    if len(matrix) != 4 or len(names) != 4 or any(len(row) != 4 for row in matrix):
        raise ValueError("Expected 4x4 confusion matrix and four class labels")
    size, x0, y0 = 72, 230, 122
    maxval = max(1, max(value for row in matrix for value in row))
    cells = []
    for i in range(4):
        for j in range(4):
            n = matrix[i][j]
            alpha = 0.08 + 0.85 * n / maxval
            x, y = x0 + size * j, y0 + size * i
            cells.append(
                f'<rect x="{x}" y="{y}" width="{size-3}" height="{size-3}" '
                f'rx="7" fill="#2563eb" fill-opacity="{alpha:.3f}"/>'
                f'<text x="{x+size/2-2}" y="{y+size/2+7}" text-anchor="middle" '
                f'font-size="21" font-weight="700" fill="#0f172a">{n}</text>'
            )
    for i, name in enumerate(names):
        cells.append(f'<text x="{x0+size*i+size/2}" y="110" font-size="12" fill="#334155" '
                     f'text-anchor="middle">{escape(name)}</text>')
        cells.append(f'<text x="218" y="{y0+size*i+size/2}" font-size="12" fill="#334155" '
                     f'text-anchor="end">{escape(name)}</text>')
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 580 490" '
        'role="img" aria-label="Measured bug classifier confusion matrix">'
        '<rect width="580" height="490" rx="18" fill="#f8fafc"/>'
        '<text x="24" y="38" fill="#0f172a" font-size="25" font-family="Arial" '
        'font-weight="700">Bug classifier confusion matrix</text>'
        '<text x="24" y="64" fill="#475569" font-size="14" font-family="Arial">'
        f'Independent labeled examples: {results["n"]} • '
        f'Accuracy {results["accuracy"]:.3f} • Macro F1 {results["macro_f1"]:.3f}</text>'
        '<g font-family="Arial">' + "".join(cells) + '</g>'
        '<text x="365" y="450" text-anchor="middle" font-size="14" fill="#475569">'
        'Predicted class →</text>'
        '<text x="24" y="450" font-size="13" fill="#475569">Rows: true class</text>'
        '</svg>'
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/confusion-matrix.svg"))
    args = parser.parse_args()
    results = json.loads(args.input.read_text(encoding="utf-8"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_confusion_matrix(results), encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
