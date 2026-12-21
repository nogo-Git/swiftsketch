"""10/26 の調査（~/gpu_survey_20261026/survey_*.txt）と 12/21 の調査を UUID で比べる。読むだけ。"""
import re, sys
from pathlib import Path
OLD = Path.home() / "gpu_survey_20261026"
NEW = Path(__file__).parent
def parse(p):
    rows, apps, smi, sec = [], {}, "", None
    if not p.exists(): return None, {}, ""
    for line in p.read_text(errors="replace").splitlines():
        if line.startswith("### "): sec = line[4:].split()[0]; continue
        if sec == "GPU" and re.match(r"^\d+,", line):
            f = [x.strip() for x in line.split(",")]
            rows.append(dict(idx=f[0], name=f[1].replace("NVIDIA ", ""), mem=f[2], used=f[3], util=f[4], uuid=f[5]))
        elif sec == "APPS" and line.startswith("GPU-"):
            f = [x.strip() for x in line.split(",")]
            apps.setdefault(f[0], set()).add(f[3] or "?")
        elif sec in ("SMI_HEAD",) and "Driver" in line: smi = re.sub(r"\s+", " ", line.strip("| "))
    return rows, apps, smi
old_loc, new_loc = {}, {}
for h in [f"npalgpu0{i}" for i in range(1, 10)]:
    o, _, osmi = parse(OLD / f"survey_{h}.txt"); n, apps, nsmi = parse(NEW / f"survey_{h}.txt")
    for r in o or []: old_loc[r["uuid"]] = (h, r["idx"], r["name"])
    for r in n or []: new_loc[r["uuid"]] = (h, r["idx"], r["name"])
    print(f"## {h}\n  old: {osmi}\n  new: {nsmi}")
    for r in n or []:
        print(f"  {r['idx']} {r['name']:<45} {r['mem']:>10} used={r['used']:>9} util={r['util']:>5} {r['uuid']} users={','.join(sorted(apps.get(r['uuid'], []))) or '-'}")
print("## changes")
for u in sorted(set(old_loc) | set(new_loc)):
    a, b = old_loc.get(u), new_loc.get(u)
    if a is None or b is None or a[:2] != b[:2]: print(f"  {u} {a} -> {b}")
