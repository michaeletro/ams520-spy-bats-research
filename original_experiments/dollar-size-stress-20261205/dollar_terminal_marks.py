"""Export qualified deadline midpoints using the pinned original archive gate."""
from pathlib import Path
import json
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "minute-deadline-purchasing-20261115"))
from minute_study_support import source_cohort
from orderbook.minute_deadline_purchasing import minute_source_opportunities

_, cohort = source_cohort()
mode = "segment_resume_same_run_epoch"
marks = {}
for program in cohort["programs"]:
    key = program["metadata"]["program_id"]
    marks[key] = {}
    for seconds in (300, 600, 900, 1800):
        terminal = minute_source_opportunities(program, seconds, mode)["actual_terminal_row"]
        marks[key][seconds] = float(terminal["midpoint"]) if terminal else None
assert len(marks) == 53
(Path(__file__).parent / "dollar_terminal_marks.json").write_text(json.dumps(marks, indent=2) + "\n")
