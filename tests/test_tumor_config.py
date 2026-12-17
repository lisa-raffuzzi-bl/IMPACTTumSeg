from pathlib import Path
import subprocess
import sys

from ruamel.yaml import YAML


ROOT = Path(__file__).resolve().parents[1]


def _resolve(tmp_path: Path, template: str) -> dict:
    checkpoint = tmp_path / "fold.safetensors"
    checkpoint.write_bytes(b"placeholder")
    output = tmp_path / f"{template}.yml"
    arguments = [
        sys.executable,
        str(ROOT / "tools" / "resolve_config.py"),
        "--template",
        str(ROOT / "configs" / template),
        "--output",
        str(output),
        "--dataset-root",
        str(tmp_path / "dataset"),
        "--splits-root",
        str(tmp_path / "splits"),
    ]
    if template == "train_3d_tumor.yml":
        arguments.extend(["--init-checkpoint", str(checkpoint)])
    subprocess.run(arguments, cwd=ROOT, check=True, capture_output=True, text=True)
    return YAML().load(output.read_text(encoding="utf-8"))


def test_original_template_stays_132_and_tumor_template_is_133(tmp_path: Path) -> None:
    original = _resolve(tmp_path, "train_3d.yml")
    tumor = _resolve(tmp_path, "train_3d_tumor.yml")
    assert original["Trainer"]["Model"]["ImpactSegResidualEncoderUNet"]["num_classes"] == 132
    assert tumor["Trainer"]["Model"]["ImpactSegResidualEncoderUNet"]["num_classes"] == 133
