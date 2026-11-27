import re

from .common import ARCHIVED, RUNTIME, DependencyError, archived_panel


def run(form, files):
    local = RUNTIME / "lab05"
    supplied = ARCHIVED / "lab05"
    source = local if all((local / file).is_file() for file in (
        "metrics.txt", "eigenfaces.png", "variance.png", "first_and_last.png", "errors.png",
    )) else supplied
    try:
        lines = (source / "metrics.txt").read_text(encoding="utf-8").splitlines()
        rows = []
        for line in lines:
            row = re.fullmatch(r"\s*(.+?)\s+(\d\.\d+)\s+(\d\.\d+)\s+(\d\.\d+)\s+(\d+)\s*", line)
            if row:
                rows.append(list(row.groups()))
        groups = [
            {"title": "Archived LFW evaluation",
             "detail": ("Locally reproduced run" if source == local else "Supplied lab outputs") +
                       " · 80/20 holdout · seed 42 · 150 whitened components. " + lines[1],
             "cards": [
                 archived_panel("Eigenfaces", source / "eigenfaces.png", "First 12 components"),
                 archived_panel("Cumulative explained variance", source / "variance.png", lines[2] + " " + lines[3]),
             ]},
            {"title": "SVM evaluation", "detail": "Class-balanced RBF SVM · " + lines[4],
             "table": {"headings": ["Class", "Precision", "Recall", "F1", "Support"], "rows": rows}},
            {"title": "Misclassified examples",
             "cards": [archived_panel("Held-out test errors", source / "errors.png",
                                       "Six examples with the true and predicted class")]},
            {"title": "First and last eigenfaces",
             "cards": [archived_panel("Components 1–3 and 148–150", source / "first_and_last.png")]},
        ]
    except (OSError, IndexError) as error:
        raise DependencyError("The LFW evidence files are incomplete. Reproduce them using the Lab 05 README command.") from error
    return {"groups": groups, "archived": True}
