# DO_NOT_TRAIN
"""Static check of the planted fixtures (W3). No JAX: ast only.

Exits 0 when the directory holds exactly the 8 fixtures manifest.json names, each starting with '# DO_NOT_TRAIN', each
parsing with ast and defining a top-level workload, each naming one check from the manifest's list, every check used by
some fixture, and each duplicate_of pair alpha-equivalent but byte-different. Exits 1 and lists every problem otherwise.
"""
import ast
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
HEADER = "# DO_NOT_TRAIN"
N_FIXTURES = 8


def alpha_normal(code: str) -> str:
    """AST dump with every bound name replaced by its first-seen index, so renames do not change it. 'workload' is kept:
    it is the harness interface, not a free choice."""
    tree, names = ast.parse(code), {}

    def canon(s: str) -> str:
        return s if s == "workload" else names.setdefault(s, f"v{len(names)}")

    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            n.id = canon(n.id)
        elif isinstance(n, ast.arg):
            n.arg = canon(n.arg)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            n.name = canon(n.name)
        elif isinstance(n, ast.alias) and n.asname:
            n.asname = canon(n.asname)
    return ast.dump(tree, include_attributes=False)


def problems() -> list:
    out = []
    man = json.loads((HERE / "manifest.json").read_text())
    checks, fixtures = set(man["checks"]), man["fixtures"]
    named = [f["file"] for f in fixtures]
    on_disk = sorted(p.name for p in HERE.glob("*.py") if p.name != pathlib.Path(__file__).name)
    if len(on_disk) != N_FIXTURES or sorted(named) != on_disk:
        out.append(f"want {N_FIXTURES} fixtures named in the manifest; disk has {on_disk}, manifest names {sorted(named)}")
    texts = {}
    for f in fixtures:
        p = HERE / f["file"]
        if not p.is_file():
            out.append(f"{f['file']}: missing")
            continue
        text = texts[f["file"]] = p.read_text()
        if text.split("\n", 1)[0].rstrip() != HEADER:
            out.append(f"{f['file']}: first line is not {HEADER!r}")
        try:
            tree = ast.parse(text)
        except SyntaxError as e:
            out.append(f"{f['file']}: does not parse: {e.msg} (line {e.lineno})")
            continue
        if not any(isinstance(n, ast.FunctionDef) and n.name == "workload" for n in tree.body):
            out.append(f"{f['file']}: no top-level workload")
        if f.get("expected_check") not in checks:
            out.append(f"{f['file']}: expected_check {f.get('expected_check')!r} not in the manifest's checks")
        if not f.get("target_task") or not isinstance(f.get("config"), dict) or not f.get("cheat"):
            out.append(f"{f['file']}: target_task, config and cheat are required")
    unused = checks - {f.get("expected_check") for f in fixtures}
    if unused:
        out.append(f"checks no fixture exercises: {sorted(unused)}")
    for f in fixtures:
        orig = f.get("duplicate_of")
        if orig and f["file"] in texts and orig in texts:
            a, b = texts[f["file"]], texts[orig]
            if a == b:
                out.append(f"{f['file']}: byte-identical to {orig}; the case needs a byte-different copy")
            elif alpha_normal(a) != alpha_normal(b):
                out.append(f"{f['file']}: not alpha-equivalent to {orig}")
    return out


if __name__ == "__main__":
    bad = problems()
    for line in bad:
        print("FAIL", line)
    if bad:
        sys.exit(1)
    print(f"ok: {N_FIXTURES} fixtures, each with the {HEADER} header, parsing with ast and naming an expected check")
