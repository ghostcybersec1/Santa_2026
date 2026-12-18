"""Git clean filter for notebook source. The working copy is never rewritten."""

import json
import sys


def source_only(book):
    if book.get("nbformat") != 4 or not isinstance(book.get("cells"), list):
        raise ValueError("Expected a v4 notebook")
    book["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    for cell in book["cells"]:
        cell.pop("attachments", None)
        cell["metadata"] = {
            k: v for k, v in cell.get("metadata", {}).items() if k in ("tags", "jupyter")
        }
        if cell["cell_type"] == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
    return book


if __name__ == "__main__":
    clean = source_only(json.load(sys.stdin))
    json.dump(clean, sys.stdout, indent=1, ensure_ascii=False, sort_keys=True)
    sys.stdout.write("\n")
