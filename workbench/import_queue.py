"""Session-only directory import queue. Metadata matching, never batch execution.

Only directories explicitly staged by the upload API enter this cache. No source
arrays are opened until the user applies one selection to a workflow root.
"""
from copy import deepcopy
from functools import wraps
from pathlib import Path, PurePosixPath
from threading import RLock
import uuid

from .import_data import COMBINATIONS, available_files, resolve_import
from .kernels.npy_io import SYNC_FILE_RE


def upload_relative_path(name):
    """A browser-relative upload name, not permission to open an arbitrary path."""
    if not isinstance(name, str) or not name or "\\" in name:
        raise ValueError("无效上传路径")
    parts = name.split("/")
    if any(part in ("", ".", "..") or ":" in part or "\x00" in part for part in parts):
        raise ValueError("无效上传路径")
    path = PurePosixPath(name)
    if path.is_absolute():
        raise ValueError("无效上传路径")
    return Path(*path.parts)


def serialized(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return call


class DirectoryImportQueue:
    def __init__(self, root):
        self._lock = RLock()
        self.root = Path(root)
        self.directories = set()
        self.groups = {}
        self.revision = 0
        self.scanned = {}

    @serialized
    def add_directories(self, paths):
        self.directories.update(str(path) for path in paths)
        self.revision += 1

    @serialized
    def scan(self, combination):
        if combination not in COMBINATIONS:
            raise ValueError("无效导入组合")
        if self.scanned.get(combination) == self.revision:
            return
        bases = COMBINATIONS[combination]
        for relative in sorted(self.directories):
            directory = self.root / "directories" / relative
            names = available_files(directory)
            name_set = set(names)
            buckets, unmatched = {}, []
            for name in names:
                match = SYNC_FILE_RE.match(name)
                if not match:
                    unmatched.append(name)
                    continue
                key = ((match["prefix"] or "").casefold(), match["mode"].casefold(), match["acq_id"])
                bucket = buckets.setdefault(key, {"eels": [], "haadf": [], "names": [], "roles": set()})
                role = "haadf" if match["kind"].upper() == "HAADF" else "eels"
                bucket["names"].append(name)
                bucket["roles"].add(role)
                if match["ext"].lower() != "json":
                    bucket[role].append(name)
            if unmatched and (not buckets or any(Path(name).suffix.lower() in (".npy", ".dm4") for name in unmatched)):
                # Only numbered groups infer data roles. The manual group can
                # combine independently renamed files from this same directory.
                buckets[("", "import", "")] = {"eels": [], "haadf": [], "names": names}
            for key, bucket in sorted(buckets.items(), key=lambda item: (item[0][1], int(item[0][2] or 0), item[0][0])):
                if key[1] != "import" and not bucket["roles"].intersection(bases):
                    continue
                group_id = "directory_" + uuid.uuid5(uuid.NAMESPACE_URL, repr((relative, combination, key))).hex
                previous = self.groups.get(group_id, {})
                files = {base: bucket[base][0] for base in bases if len(bucket[base]) == 1}
                files.update(previous.get("manual_files", {}))
                allowed = sorted((set(bucket["names"]) | set(previous.get("selection", {}).get("available", []))) & name_set)
                selection = resolve_import(directory, combination=combination, files=files, allow_uncalibrated=True, _available=allowed)
                self.groups[group_id] = {"group_id": group_id, "directory": directory, "relative_directory": relative,
                    "acq_id": key[2], "label": f"{relative} · {key[0] + '_' if key[0] else ''}{key[1].capitalize()} {key[2]}".strip(),
                    "selection": selection, "dataset_key": previous.get("dataset_key", ""),
                    "manual_files": previous.get("manual_files", {})}
        self.scanned[combination] = self.revision

    @serialized
    def get(self, group_id):
        if group_id not in self.groups:
            raise ValueError("目录缓存已失效，请重新上传")
        return self.groups[group_id]

    @serialized
    def add_files(self, group_id, names):
        group = self.get(group_id)
        group["selection"]["available"] = sorted(set(group["selection"]["available"]) | set(names))
        self.revision += 1

    @serialized
    def resolve(self, group_id, files, *, allow_uncalibrated=True):
        group = self.get(group_id)
        previous = group["selection"]
        allowed = set(previous["available"])
        if any(name and name not in allowed for name in files.values()):
            raise ValueError("文件不属于所选缓存组")
        merged = {**previous["files"], **files}
        # A sidecar matched or chosen for the previous data file describes that file only.
        stale = [role + "_json" for role, name in files.items()
                 if not role.endswith("_json") and role + "_json" not in files
                 and previous["files"].get(role) and name != previous["files"][role]]
        for role in stale:
            merged.pop(role, None)
        selection = resolve_import(group["directory"], combination=previous["combination"], files=merged,
                                   allow_uncalibrated=allow_uncalibrated, _available=sorted(allowed))
        group["selection"] = selection
        for role in stale:
            group["manual_files"].pop(role, None)
        group["manual_files"].update(files)
        return selection

    @serialized
    def mark_applied(self, group_id, dataset_key):
        self.get(group_id)["dataset_key"] = dataset_key

    @serialized
    def summary(self, combination):
        self.scan(combination)
        groups = []
        for group in self.groups.values():
            selection = group["selection"]
            if selection["combination"] != combination:
                continue
            groups.append({key: value for key, value in group.items() if key not in ("directory", "selection", "manual_files")} |
                          {"selection": deepcopy(selection), "status": "waiting_batch" if selection["complete"] else "needs_files",
                           "batch_status": "pending"})
        return {"groups": groups, "total": len(groups),
                "ready_count": sum(group["selection"]["complete"] for group in groups), "execution_supported": False}
