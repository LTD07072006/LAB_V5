import json
from pathlib import Path

p = Path("kaggle_push/kernel/run.ipynb")
with open(p, "r", encoding="utf-8") as f:
    nb = json.load(f)

new_cell_3 = [
    "try:\n",
    "    import ultralytics\n",
    '    print("ultralytics co san:", ultralytics.__version__)\n',
    "except ImportError:\n",
    '    print("chua co ultralytics -> cai dat")\n',
    '    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics"], check=False)\n',
    "\n",
    "import ultralytics.nn.modules as modules\n",
    "import ultralytics.nn.modules.head as head\n",
    'if not hasattr(head, "Pose26") and hasattr(head, "Pose"):\n',
    "    head.Pose26 = head.Pose\n",
    'if not hasattr(modules, "Pose26") and hasattr(head, "Pose"):\n',
    "    modules.Pose26 = head.Pose\n",
    'print("Pose26 alias registered OK")\n'
]

nb["cells"][3]["source"] = new_cell_3

with open(p, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print("Updated Cell 3 in run.ipynb cleanly.")
