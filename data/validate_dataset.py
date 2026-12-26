#!/usr/bin/env python3
"""Pre-flight dataset validator for Aegis Sec AI (runs on CPU, 0 GPU cost)."""

import json
import sys
from pathlib import Path

REQUIRED_ROLES = {"system", "user", "assistant"}


def validate_jsonl(path: Path) -> tuple[int, int]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    count = 0
    total_chars = 0
    with path.open("r", encoding="utf-8") as f:
        for idx, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            msgs = row.get("messages")
            if not isinstance(msgs, list) or len(msgs) < 2:
                raise ValueError(f"Line {idx}: 'messages' must be a list with >= 2 turns.")
            roles = set()
            for m in msgs:
                role = m.get("role")
                content = m.get("content")
                if role not in REQUIRED_ROLES:
                    raise ValueError(f"Line {idx}: invalid role '{role}'.")
                if not isinstance(content, str) or not content.strip():
                    raise ValueError(f"Line {idx}: empty content for role '{role}'.")
                roles.add(role)
                total_chars += len(content)
            if "user" not in roles or "assistant" not in roles:
                raise ValueError(f"Line {idx}: must contain both 'user' and 'assistant' turns.")
            count += 1

    if count == 0:
        raise ValueError("Dataset contains 0 valid examples.")
    return count, total_chars


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/cyber_audit_train.jsonl")
    n, chars = validate_jsonl(target)
    est_tokens = chars // 4
    print(f"OK: {n} valid ChatML examples in {target} (~{est_tokens} estimated tokens).")
