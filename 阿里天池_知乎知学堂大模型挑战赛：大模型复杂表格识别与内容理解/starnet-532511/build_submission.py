"""Bundle the two source modules into the official three-item ZIP layout."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import zipfile


def build(output):
    root = Path(__file__).resolve().parent
    parts = []
    for name in ("planner.py", "starnet_model.py"):
        text = (root / name).read_text(encoding="utf-8")
        text = "\n".join(line for line in text.splitlines()
                         if not line.startswith("from __future__ import ")
                         and line != "from planner import Planner")
        parts.append(text)
    model = "\n\n".join(parts) + "\n"
    ast.parse(model)
    entries = {"starnet_model.py": model.encode(),
               "config.json": (root / "config.json").read_text(encoding="utf-8").encode()}
    for prompt in sorted((root / "prompt").glob("*.txt")):
        entries["prompt/" + prompt.name] = prompt.read_text(encoding="utf-8").encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, value in sorted(entries.items()):
            item = zipfile.ZipInfo(name, (2026, 9, 20, 0, 0, 0))
            item.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(item, value)
    return {"file": str(output), "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            "members": sorted(entries), "size_bytes": output.stat().st_size}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "dist/team_submission.zip")
    print(json.dumps(build(parser.parse_args().output), ensure_ascii=False, indent=2))
