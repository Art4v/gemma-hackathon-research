# Match MultiKernelBench references to KernelBench tasks, by normalized name and by identical forward() AST.
# Run from a dir holding clones: repo/ = wzzll123/MultiKernelBench @ 460a972, kb/ = ScalingIntelligence/KernelBench @ 423217d.
# Writes mkb_vs_kb.json: one row per MultiKernelBench task (npukernelbench_* skipped) with kb_name and kb_forward match lists.
import re, sys, pathlib, ast, json
def norm_name(s): return re.sub(r'[^a-z0-9]', '', re.sub(r'^\d+_', '', s).lower())
def body_sig(p):
    # forward() source with whitespace/comments stripped: catches copies that were renamed
    try: t = ast.parse(p.read_text())
    except Exception: return None
    for n in ast.walk(t):
        if isinstance(n, ast.FunctionDef) and n.name == 'forward':
            return ast.dump(n.body and ast.Module(body=n.body, type_ignores=[]))
    return None
kb = {}
for p in sorted(pathlib.Path('kb/KernelBench').glob('level[1-4]/*.py')):
    kb[p.parent.name + '/' + p.stem] = (norm_name(p.stem), body_sig(p), p.read_text())
mkb = sorted(p for p in pathlib.Path('repo/reference').glob('*/*.py') if not p.parent.name.startswith('npukernelbench') and not p.name.startswith('_'))
rows = []
for p in mkb:
    n, s, txt = norm_name(p.stem), body_sig(p), p.read_text()
    by_name = [k for k, v in kb.items() if v[0] == n]
    by_body = [k for k, v in kb.items() if s and v[1] == s]
    rows.append({"mkb": p.parent.name + '/' + p.stem, "kb_name": by_name, "kb_forward": by_body})
json.dump(rows, open('mkb_vs_kb.json', 'w'), indent=1)
from collections import Counter
c = Counter()
for r in rows:
    cat = r['mkb'].split('/')[0]
    hit = bool(r['kb_name'] or r['kb_forward'])
    c[(cat, hit)] += 1
cats = sorted({k[0] for k in c})
tot = sum(c.values()); hits = sum(v for k, v in c.items() if k[1])
for cat in cats: print(f"{cat:15s} {c[(cat,True)]:3d} / {c[(cat,True)]+c[(cat,False)]:3d}")
print('total', hits, '/', tot)
lv = Counter(k.split('/')[0] for r in rows for k in set(r['kb_name'] + r['kb_forward']))
print('matched KB tasks by level', dict(lv))
