import ast
import os
import re
import subprocess
import sys
import uuid
from pathlib import Path


BLOCKED_CODE_PATTERNS = (
    r"\bos\.system\s*\(",
    r"\bsubprocess\.",
    r"\bshutil\.rmtree\s*\(",
    r"\bPath\s*\([^)]*\)\.unlink\s*\(",
    r"\bopen\s*\([^)]*['\"]w",
    r"\beval\s*\(",
    r"\bexec\s*\(",
)


def validate_generated_code(code: str, mode: str, timeout_seconds: int) -> tuple[bool, str]:
    blocked = [pattern for pattern in BLOCKED_CODE_PATTERNS if re.search(pattern, code)]
    if blocked:
        return False, "Generated code contains blocked operations: " + ", ".join(blocked)

    try:
        ast.parse(code)
    except SyntaxError as error:
        return False, f"Syntax error: {error}"

    if mode == "none":
        return True, "Skipped execution check after syntax validation."

    if mode == "syntax":
        return True, "Syntax validation passed."

    if mode != "subprocess":
        return False, f"Unsupported RAG_CODE_CHECK_MODE={mode!r}. Use syntax, subprocess, or none."

    temp_root = Path(os.getenv("RAG_TEMP_DIR", ".tmp"))
    temp_root.mkdir(parents=True, exist_ok=True)

    temp_dir = temp_root / f"rag_agent_{uuid.uuid4().hex}"
    temp_dir.mkdir(parents=True, exist_ok=False)
    script_path = temp_dir / "generated_solution.py"
    script_path.write_text(code, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, script_path.name],
        cwd=temp_dir,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        check=False,
    )

    output = "\n".join(part for part in (result.stdout, result.stderr) if part).strip()
    if result.returncode == 0:
        return True, output or "Subprocess execution completed successfully."

    return False, output or f"Subprocess exited with code {result.returncode}."
