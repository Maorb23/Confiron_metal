import ast
import json
from pathlib import Path


def test_notebook_cells_compile():
    root = Path(__file__).resolve().parents[1]
    notebook = json.loads((root / "notebooks/metal_campaign.ipynb").read_text())
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
