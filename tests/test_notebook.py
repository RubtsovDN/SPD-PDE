"""Границы кода эксперимента и представления результатов."""

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_notebook_only_orchestrates_and_plots():
    notebook = json.loads((ROOT / "PDE_ABC.ipynb").read_text(encoding="utf-8"))
    definitions = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse("".join(cell["source"]))
        assert not any(isinstance(node, definitions) for node in ast.walk(tree)), cell["id"]
        assert not any(o["output_type"] == "error" for o in cell["outputs"]), cell["id"]


def test_package_has_no_notebook_or_plotting_imports():
    for path in (ROOT / "pdeid").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                imports.add((node.module or "").split(".")[0])
        assert imports.isdisjoint({"IPython", "matplotlib", "seaborn", "plotly", "graphviz"}), (
            path.name
        )
