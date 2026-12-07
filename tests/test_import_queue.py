"""Directory metadata matching and session cache contracts; no batch execution."""
import asyncio
import importlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from fastapi import HTTPException

from workbench.engine import WorkbenchEngine
from workbench.import_queue import DirectoryImportQueue, upload_relative_path


class DirectoryQueueTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cache = DirectoryImportQueue(self.root)

    def stage(self, parent, *names):
        path = self.root / "directories" / parent
        path.mkdir(parents=True, exist_ok=True)
        for name in names:
            (path / name).write_bytes(b"metadata-only fixture; decoding is forbidden")
        self.cache.add_directories([parent])

    def test_all_numbers_are_cached_without_opening_arrays_or_running_a_workflow(self):
        for number in (130, 129):
            self.stage("run", f"Sequence Synchronized EELS {number}.npy", f"Sequence Synchronized HAADF {number}.dm4")
        self.stage("run", "Sequence Synchronized EELS 129.json")
        with patch("numpy.load", side_effect=AssertionError("must not load arrays")):
            result = self.cache.summary("paired")
        self.assertEqual(result["total"], 2)
        self.assertEqual(result["ready_count"], 2)
        self.assertFalse(result["execution_supported"])
        self.assertEqual([g["acq_id"] for g in result["groups"]], ["129", "130"])
        for group in result["groups"]:
            self.assertEqual(group["status"], "waiting_batch")
            self.assertEqual(group["batch_status"], "pending")
            self.assertNotIn("directory", group)
        self.assertTrue(result["groups"][1]["selection"]["warnings"])
        with patch("workbench.import_queue.available_files", side_effect=AssertionError("unchanged cache must not rescan")):
            self.assertEqual(result, self.cache.summary("paired"))

    def test_suffixes_match_all_four_roles_with_or_without_a_prefix(self):
        names = {"eels": "eElS.NPY", "eels_json": "EELS.json", "haadf": "HAADF.npy", "haadf_json": "haadf.JSON"}
        prefixed = dict(eels="Sample-EELS.npy", eels_json="Sample_EELS.json",
                        haadf="sample HAADF.npy", haadf_json="sample HAADF.json")
        self.stage("run", *names.values(), *prefixed.values(), "q__axis.npy")
        groups = self.cache.summary("paired")["groups"]
        ready = [g for g in groups if g["selection"]["complete"]]
        self.assertEqual([g["selection"]["files"] for g in ready], [names, prefixed])
        self.assertTrue(all("q__axis.npy" not in g["selection"]["available"] for g in ready))
        for mode in ("eels", "haadf"):
            self.assertEqual(self.cache.summary(mode)["ready_count"], 2)

    def test_suffix_groups_remain_isolated_and_do_not_guess_formats_or_json(self):
        self.stage("run/first", "A-EELS.npy", "A-EELS.dm4", "A-EELS.json", "A-HAADF.npy", "A_HAADF.json", "A.HAADF.json")
        self.stage("run/first", "B-EELS.npy", "C-HAADF.npy")
        self.stage("run/second", "B-HAADF.npy", "A-EELS.json")
        groups = self.cache.summary("paired")["groups"]
        self.assertEqual(len(groups), 6)
        self.assertTrue(all(not g["selection"]["complete"] for g in groups))
        manual = next(g for g in groups if g["label"] == "run/first · Import")
        self.assertTrue(self.cache.resolve(manual["group_id"], {"eels": "B-EELS.npy", "haadf": "C-HAADF.npy"})["complete"])
        ambiguous = next(g["selection"] for g in groups if g["label"] == "run/first · a")
        self.assertEqual(ambiguous["files"], dict(eels="", eels_json="", haadf="A-HAADF.npy", haadf_json=""))
        json_only = next(g["selection"] for g in groups if g["label"] == "run/second · a")
        self.assertEqual(json_only["files"]["eels_json"], "A-EELS.json")
        self.assertEqual(json_only["files"]["eels"], "")

    def test_subdirectories_and_prefixes_do_not_cross_pair_same_number(self):
        self.stage("run/one", "Sequence Synchronized EELS 129.npy")
        self.stage("run/two", "Sequence Synchronized HAADF 129.dm4")
        self.stage("run/one", "other_Sequence Synchronized HAADF 129.dm4")
        groups = self.cache.summary("paired")["groups"]
        self.assertEqual(len(groups), 3)
        self.assertTrue(all(not g["selection"]["complete"] for g in groups))
        self.assertEqual(len({g["group_id"] for g in groups}), 3)
        for group in groups:
            files = [name for name in group["selection"]["files"].values() if name]
            self.assertLessEqual(len(files), 1)

    def test_ambiguous_formats_wait_quietly_and_explicit_roles_survive_refresh(self):
        self.stage("run", "Sequence Synchronized EELS 129.npy", "Sequence Synchronized EELS 129.dm4",
                   "Sequence Synchronized HAADF 129.dm4")
        group, = self.cache.summary("paired")["groups"]
        self.assertFalse(group["selection"]["complete"])
        self.assertEqual(group["selection"]["files"]["eels"], "")
        self.cache.resolve(group["group_id"], {"eels": "Sequence Synchronized EELS 129.dm4"})
        refreshed, = self.cache.summary("paired")["groups"]
        self.assertTrue(refreshed["selection"]["complete"])
        self.assertEqual(refreshed["selection"]["files"]["eels"], "Sequence Synchronized EELS 129.dm4")
        with self.assertRaises(ValueError):
            self.cache.resolve(group["group_id"], {"eels": "not-in-group.npy"})

    def test_later_json_supplements_a_group_and_manual_arbitrary_names_are_supported(self):
        self.stage("run", "Sequence Synchronized EELS 129.npy")
        group, = self.cache.summary("eels")["groups"]
        self.assertTrue(group["selection"]["complete"])
        self.assertTrue(group["selection"]["warnings"])
        self.stage("run", "Sequence Synchronized EELS 129.json")
        group, = self.cache.summary("eels")["groups"]
        self.assertEqual(group["selection"]["files"]["eels_json"], "Sequence Synchronized EELS 129.json")
        self.assertFalse(group["selection"]["warnings"])
        self.stage("manual", "arbitrary.npy", "calibration.json")
        manual = next(g for g in self.cache.summary("eels")["groups"] if g["relative_directory"] == "manual")
        self.assertFalse(manual["selection"]["complete"])
        result = self.cache.resolve(manual["group_id"], {"eels": "arbitrary.npy", "eels_json": "calibration.json"})
        self.assertTrue(result["complete"])

    def test_manual_directory_group_can_pair_a_renamed_companion_without_guessing(self):
        eels, haadf = "Sequence Synchronized EELS 129", "Renamed detector"
        self.stage("run", eels + ".npy", eels + ".json", haadf + ".npy", haadf + ".JSON")
        groups = self.cache.summary("paired")["groups"]
        manual = next(g for g in groups if not g["acq_id"])
        numbered = next(g for g in groups if g["acq_id"])
        self.assertFalse(manual["selection"]["complete"])
        self.assertFalse(numbered["selection"]["complete"])
        self.assertNotIn(haadf + ".npy", numbered["selection"]["available"])
        resolved = self.cache.resolve(manual["group_id"], {"eels": eels + ".npy", "haadf": haadf + ".npy"},
                                      allow_uncalibrated=False)
        self.assertTrue(resolved["complete"])
        self.assertEqual(resolved["files"]["eels_json"], eels + ".json")
        self.assertEqual(resolved["files"]["haadf_json"], haadf + ".JSON")

    def test_switching_the_data_file_does_not_keep_the_previous_sidecar(self):
        self.stage("run", "coreloss.npy", "coreloss.json", "lowloss.npy", "lowloss.json", "bare.npy", "shared.json")
        group, = self.cache.summary("eels")["groups"]
        gid = group["group_id"]
        self.assertEqual(self.cache.resolve(gid, {"eels": "coreloss.npy"})["files"]["eels_json"], "coreloss.json")
        # Only the data role changes: the same-stem sidecar must be matched again.
        self.assertEqual(self.cache.resolve(gid, {"eels": "lowloss.npy"})["files"]["eels_json"], "lowloss.json")
        # No same-stem sidecar: report uncalibrated instead of reusing the previous file's JSON.
        result = self.cache.resolve(gid, {"eels": "bare.npy"})
        self.assertEqual(result["files"]["eels_json"], "")
        refreshed, = self.cache.summary("eels")["groups"]
        self.assertEqual(refreshed["selection"]["files"], {"eels": "bare.npy", "eels_json": ""})
        # An explicit sidecar is still honoured, in the same request or a later one.
        self.assertEqual(self.cache.resolve(gid, {"eels_json": "shared.json"})["files"],
                         {"eels": "bare.npy", "eels_json": "shared.json"})
        self.assertEqual(self.cache.resolve(gid, {"eels": "coreloss.npy", "eels_json": "shared.json"})["files"],
                         {"eels": "coreloss.npy", "eels_json": "shared.json"})
        self.stage("run", "later.npy")
        refreshed, = self.cache.summary("eels")["groups"]
        self.assertEqual(refreshed["selection"]["files"], {"eels": "coreloss.npy", "eels_json": "shared.json"})
        self.assertEqual(self.cache.resolve(gid, {"eels": "lowloss.npy"})["files"]["eels_json"], "lowloss.json")
        refreshed, = self.cache.summary("eels")["groups"]
        self.assertEqual(refreshed["selection"]["files"]["eels_json"], "lowloss.json")

    def test_sidecar_chosen_before_any_data_file_is_kept(self):
        self.stage("manual", "arbitrary.npy", "calibration.json")
        group, = self.cache.summary("eels")["groups"]
        self.cache.resolve(group["group_id"], {"eels_json": "calibration.json"})
        result = self.cache.resolve(group["group_id"], {"eels": "arbitrary.npy"})
        self.assertEqual(result["files"], {"eels": "arbitrary.npy", "eels_json": "calibration.json"})

    def test_unknown_directories_are_not_scanned_and_group_ids_can_rebind_on_reupload(self):
        self.stage("run", "Sequence Synchronized EELS 129.npy")
        key = self.cache.summary("eels")["groups"][0]["group_id"]
        restored = DirectoryImportQueue(self.root)
        self.assertEqual(restored.summary("eels")["total"], 0)
        restored.add_directories(["run"])
        self.assertEqual(restored.summary("eels")["groups"][0]["group_id"], key)
        with self.assertRaises(ValueError):
            restored.get("forged-id")

    def test_relative_paths_cannot_escape_the_session(self):
        for value in ("../escape.npy", "/tmp/escape.npy", "root/../escape.npy", "root//f.npy", "C:/f.npy", "root\\f.npy", "root/./f.npy"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                upload_relative_path(value)
        self.assertEqual(upload_relative_path("root/sub/file.npy"), Path("root/sub/file.npy"))

    def test_server_stages_all_groups_without_loading_then_applies_only_one_and_cleans_up(self):
        module = importlib.import_module("workbench.server")
        engine = WorkbenchEngine(self.root)
        buffer = io.BytesIO(); np.save(buffer, np.ones((2, 3, 8)))
        class Upload:
            def __init__(self, name, data):
                self.filename, self.data, self.offset = name, data, 0
            async def read(self, size):
                if not 0 < size <= 1024 * 1024:
                    raise AssertionError("unbounded read")
                result = self.data[self.offset:self.offset + size]; self.offset += len(result); return result
        async def exercise():
            async with module.lifespan(module.app):
                paths = [f"run/Sequence Synchronized EELS {n}.npy" for n in (129, 130)]
                with patch("numpy.load", side_effect=AssertionError("queue must not decode")):
                    result = await module.api_upload_directory([Upload(name, buffer.getvalue()) for name in paths], combination="eels")
                self.assertEqual(result["queue"]["total"], 2)
                self.assertFalse(engine.nodes)
                self.assertFalse(engine.datasets)  # pending batch inputs do not leak into Play's sources
                self.assertFalse(engine.cached_packets)
                first = result["queue"]["groups"][0]
                with self.assertRaises(HTTPException) as error:
                    module.api_apply_import(module.ImportSelectionReq(combination="eels", group_id=first["group_id"], allow_uncalibrated=False))
                self.assertEqual(error.exception.status_code, 400)
                self.assertFalse(engine.nodes)
                applied = module.api_apply_import(module.ImportSelectionReq(combination="eels", group_id=first["group_id"]))
                self.assertEqual(len(applied["state"]["nodes"]), 1)
                self.assertEqual(engine.cached_packets[applied["node_id"]].coords["E"].unit, "ch")
                self.assertEqual(len(engine.datasets), 1)
                boot = module.api_bootstrap()
                self.assertEqual(boot["import_queue"]["total"], 2)
                self.assertFalse((module.DATA_DIR / ".workbench-imports.json").exists())
                original = module.DATA_DIR / "directories" / paths[0]
                with self.assertRaises(HTTPException) as error:
                    await module.api_upload_directory([Upload(paths[0], b"different")], combination="eels")
                self.assertEqual(error.exception.status_code, 409)
                self.assertEqual(original.read_bytes(), buffer.getvalue())
                with self.assertRaises(HTTPException) as error:
                    await module.api_upload_directory([Upload("../escape.npy", b"bad")], combination="eels")
                self.assertEqual(error.exception.status_code, 400)
                directory = module.DATA_DIR
            self.assertIsNone(module.IMPORT_QUEUE)
            self.assertFalse(directory.exists())
        with patch.multiple(module, engine=engine, IMPORT_QUEUE=None):
            asyncio.run(exercise())


if __name__ == "__main__":
    unittest.main()
