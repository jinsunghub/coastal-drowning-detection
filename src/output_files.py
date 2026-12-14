"""Stage an output beside its destination, then publish it with os.replace."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
from uuid import uuid4


@contextmanager
def staged_path(destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.parent / f".{destination.name}.{uuid4().hex}.tmp"
    # VideoWriter selects its container from the final extension, including on Windows.
    if destination.suffix.lower() in {".mp4", ".m4v", ".mov", ".avi", ".mkv", ".webm", ".mpg", ".mpeg", ".ts", ".wmv"}:
        temp = temp.with_name(temp.name + destination.suffix)
    # The UUID can push a valid Windows output path past the legacy 260-character limit.
    if os.name == "nt":
        absolute = os.path.abspath(temp)
        if len(absolute) >= 260 and not absolute.startswith("\\\\?\\"):
            extended = "\\\\?\\UNC\\" + absolute[2:] if absolute.startswith("\\\\") else "\\\\?\\" + absolute
            temp = Path(extended)
    temp.touch(exist_ok=False)
    try:
        yield temp
        os.replace(temp, destination)
    finally:
        if temp.exists():
            temp.unlink()


def save_json(destination, data, indent=None):
    with staged_path(destination) as temp, temp.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=indent)
