import json
from pathlib import Path

DATA = Path("training/train.jsonl")
ALLOWED = {"instruction", "input", "output", "prompt", "response"}

def main():
    if not DATA.exists():
        raise SystemExit("Missing training/train.jsonl")
    rows = []
    for line_no, line in enumerate(DATA.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"Line {line_no}: invalid JSON: {exc}")
        if not isinstance(row, dict):
            raise SystemExit(f"Line {line_no}: each record must be a JSON object")
        if not (row.get("instruction") or row.get("prompt")):
            raise SystemExit(f"Line {line_no}: add 'instruction' or 'prompt'")
        if not (row.get("output") or row.get("response")):
            raise SystemExit(f"Line {line_no}: add 'output' or 'response'")
        if not all(isinstance(row.get(k, ""), str) for k in ALLOWED):
            raise SystemExit(f"Line {line_no}: fields must be strings")
        rows.append(row)
    if not rows:
        raise SystemExit("Dataset is empty. Add at least one JSONL example to training/train.jsonl")
    print(f"Dataset OK: {len(rows)} examples")
    
if __name__ == "__main__":
    main()
