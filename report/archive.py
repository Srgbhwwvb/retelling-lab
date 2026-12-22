from pathlib import Path
import zipfile

root = Path(__file__).resolve().parents[1]
paths = [
    ".gitignore",
    "PROTOCOL.md",
    "EXTENSION.md",
    "refined.py",
    "language.py",
    "extended.py",
    "exact.py",
    "contrast.py",
    "evaluate_change.py",
    "tests/test_extended.py",
    "results/extended.json",
    "results/validation.json",
    "README.md",
    "app.py",
    "corpus.py",
    "features.py",
    "models.py",
    "rules.py",
    "study.py",
    "review.py",
    "encode.py",
    "statistics_lab.py",
    "demo.html",
    "example.json",
    "review.html",
    "prepare.sh",
    "weights.sha256",
    "requirements.txt",
    "requirements-core.txt",
    "tests/test_lab.py",
    "results/model.json",
    "results/initial.json",
    "results/study.json",
    "results/review.json",
    "results/development.patch",
]
with zipfile.ZipFile(root / "report/code.zip", "w") as archive:
    for name in paths:
        z = zipfile.ZipInfo("retelling-lab/" + name, (2026, 12, 22, 0, 0, 0))
        archive.writestr(
            z, (root / name).read_bytes(), compress_type=zipfile.ZIP_DEFLATED
        )
