"""Publish complete UTF-8 text without truncating a previously reviewed file."""
import os
from tempfile import NamedTemporaryFile
from pathlib import Path


def publish_text(path, content, *, replace=False):
    # Stage on the same filesystem. An interrupted write cannot expose a partial
    # recipe or a half-written Python module to another reader/startup.
    tmp = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as stream:
            tmp = Path(stream.name)
            stream.write(content)
        if replace:
            os.replace(tmp, path)
        else:
            os.link(tmp, path)  # atomic create-only, including against other processes
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
