#!/usr/bin/env python3
# Remove duplicates by exact 'command' string. Keep the first occurrence.

import argparse, json
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_jsonl", required=True, help="Input JSONL")
    ap.add_argument("--out_jsonl", required=True, help="Output JSONL (deduplicated)")
    args = ap.parse_args()

    in_path = Path(args.in_jsonl)
    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    seen = set()
    total = kept = dropped = 0

    with in_path.open("r", encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for line_no, line in enumerate(fin, 1):
            line = line.strip()
            if not line:
                continue
            total += 1
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                # Skip bad lines silently; comment out to raise instead
                continue
            cmd = obj.get("command")
            if not isinstance(cmd, str):
                continue
            if cmd in seen:
                dropped += 1
                continue
            seen.add(cmd)
            fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
            kept += 1

    print(f"Input lines: {total}")
    print(f"Unique commands kept: {kept}")
    print(f"Duplicates removed: {dropped}")

if __name__ == "__main__":
    main()
