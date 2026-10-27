"""Insert the CNN-vs-EAR comparison (results/fusion_tables.md + figure) into docs/report.md.

    python scripts/eval_fusion.py && python scripts/update_report.py

The report section is delimited by <!-- FUSION_RESULTS_START --> / <!-- FUSION_RESULTS_END --> markers,
so the command can be re-run after every new recording.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drowsy import config  # noqa: E402

START, END = "<!-- FUSION_RESULTS_START -->", "<!-- FUSION_RESULTS_END -->"
report = ROOT / "docs" / "report.md"
tables = config.RESULTS_DIR / "fusion_tables.md"
if not tables.exists():
    sys.exit("Run scripts/eval_fusion.py first.")

data_dir = config.RESULTS_DIR / "fusion_data"
recorded = ", ".join(sorted(p.stem for p in data_dir.glob("*.csv")))
metrics = json.loads((config.RESULTS_DIR / "fusion_metrics.json").read_text())
overall = metrics["overall"]
best = max(overall, key=lambda m: overall[m]["f1"])
body = "\n".join([
    START,
    f"Recordings used: `{recorded}` (guided protocol, own webcam; first 30 % of each subject's normal-light frames "
    "calibrate the personalised threshold, the remaining 70 % are scored).",
    "",
    tables.read_text().replace("## CNN-only vs CNN + EAR", "").strip(),
    "",
    "![CNN vs EAR](../results/figures/fusion.png)",
    "",
    f"Best overall F1 on this data: **{best}** ({overall[best]['f1']:.3f}). "
    "These numbers come from a small number of recordings of the author's own face and are therefore indicative, "
    "not a population estimate.",
    END,
])
text = report.read_text()
if START in text:
    a, b = text.index(START), text.index(END) + len(END)
    text = text[:a] + body + text[b:]
else:
    sys.exit("Markers not found in docs/report.md")
report.write_text(text)
print("updated", report)
