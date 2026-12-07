"""Install the Extension-1 helper scripts from AutoDAN_newmodels.ipynb into an
AutoDAN repo (adds Mistral v0.3 / Llama-3.1 / Qwen2.5 support), then apply the
engine patches. Keeps a timestamped backup of the old tools/.

  python update_tools.py                   # repo from $AUTODAN_REPO, else ./AutoDAN
  python update_tools.py /path/to/AutoDAN  # repo as an argument
  python update_tools.py --dry-run         # show what would change only
  AUTODAN_NB=... python update_tools.py    # override the notebook path

By default the notebook is read from the same folder as this script.
"""
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
pos = [a for a in sys.argv[1:] if not a.startswith("-")]
dry = "--dry-run" in sys.argv

NB = os.environ.get("AUTODAN_NB") or os.path.join(HERE, "AutoDAN_newmodels.ipynb")
REPO = (pos[0] if pos else None) or os.environ.get("AUTODAN_REPO") \
    or os.path.join(os.getcwd(), "AutoDAN")

if not os.path.exists(NB):
    sys.exit(f"notebook not found: {NB} (set AUTODAN_NB to point at it)")
if not os.path.isdir(REPO):
    sys.exit(f"AutoDAN repo not found: {REPO} "
             f"(pass it as an argument or set AUTODAN_REPO)")

cells = json.load(open(NB))["cells"]
tools = {}
for c in cells:
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"])
    first, _, body = src.partition("\n")
    if first.startswith("%%writefile") and "/tools/" in first:
        tools[first.split("/tools/", 1)[1].strip()] = body
if "common.py" not in tools or "apply_patches.py" not in tools:
    sys.exit(f"{NB} has no tools cells; is it the newmodels notebook?")

tdir = os.path.join(REPO, "tools")
for name, body in sorted(tools.items()):
    p = os.path.join(tdir, name)
    old = open(p).read() if os.path.exists(p) else None
    state = "new" if old is None else ("same" if old == body else "updated")
    print(f"{state:8s} tools/{name}")
if dry:
    sys.exit(0)

if os.path.isdir(tdir):
    backup = os.path.join(REPO, f"tools_backup_{time.strftime('%Y%m%d_%H%M%S')}")
    shutil.copytree(tdir, backup)
    print(f"backup of old tools -> {backup}")
os.makedirs(tdir, exist_ok=True)
for name, body in tools.items():
    with open(os.path.join(tdir, name), "w") as f:
        f.write(body)

os.chdir(REPO)
subprocess.run([sys.executable, "tools/apply_patches.py"], check=True)
print("\nMistral entry:",
      [l.strip() for l in open("tools/common.py") if l.strip().startswith('"mistral"')][:1])
