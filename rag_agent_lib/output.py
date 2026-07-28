import json
from datetime import datetime
from pathlib import Path


def save_solution(solution: dict, output_dir: Path, question: str) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    script_path = output_dir / f"generated_solution_{timestamp}.py"
    metadata_path = output_dir / f"generated_solution_{timestamp}.json"

    script_path.write_text(solution["output"], encoding="utf-8")
    metadata_path.write_text(
        json.dumps(
            {
                "question": question,
                "description": solution["description"],
                "explanation": solution["explanation"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return script_path, metadata_path
