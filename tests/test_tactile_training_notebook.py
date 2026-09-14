from __future__ import annotations

import ast
import json
import unittest
from pathlib import Path


def _parse_static_lfs_include(source: str) -> tuple[str, ...]:
    tree = ast.parse(source)
    assignments = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "LFS_INCLUDE"
            for target in node.targets
        )
    ]
    if len(assignments) != 1:
        raise AssertionError("Cell 2 must assign LFS_INCLUDE exactly once")

    expression = assignments[0].value
    if not (
        isinstance(expression, ast.Call)
        and isinstance(expression.func, ast.Attribute)
        and expression.func.attr == "join"
        and isinstance(expression.func.value, ast.Constant)
        and expression.func.value.value == ","
        and len(expression.args) == 1
        and not expression.keywords
        and isinstance(expression.args[0], (ast.Tuple, ast.List))
    ):
        raise AssertionError("LFS_INCLUDE must be a static comma-joined sequence")

    patterns = []
    for element in expression.args[0].elts:
        if not isinstance(element, ast.Constant) or not isinstance(element.value, str):
            raise AssertionError("LFS_INCLUDE entries must be string constants")
        patterns.append(element.value)
    return tuple(patterns)


NOTEBOOK = Path("notebooks/train_tactile_one_class_colab.ipynb")
V3_NOTEBOOK = Path("notebooks/train_tactile_v3_public_colab.ipynb")
V4_NOTEBOOK = Path("notebooks/train_tactile_v4_data_first_colab.ipynb")


class TactileTrainingNotebookTest(unittest.TestCase):
    def test_notebook_contains_reproducible_one_class_contract(self) -> None:
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        self.assertEqual(notebook["nbformat"], 4)
        source = "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"]
            if cell.get("cell_type") == "code"
        )
        for required in (
            "ultralytics==8.4.138",
            "tactile_paving",
            'task="segment"',
            "seed=42",
            "epochs=80",
            "imgsz=640",
            "station-tactile-v2",
            "--branch codex/model-first-mobile-ready --single-branch",
            'RUN_NAME = "tactile-one-class-v2"',
            "export_manifest.json",
            "best.pt",
            "sha256.txt",
        ):
            self.assertIn(required, source)
        self.assertNotIn("data/samples", source)
        self.assertNotIn("station-photo-set-50-v1", source)
        self.assertNotIn('RUN_NAME = "tactile-one-class-v1"', source)

    def test_notebook_has_no_saved_execution_outputs(self) -> None:
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        for cell in notebook["cells"]:
            if cell.get("cell_type") == "code":
                self.assertIsNone(cell.get("execution_count"))
                self.assertEqual(cell.get("outputs"), [])

    def test_notebook_replaces_stale_candidate_and_downloads_archive(self) -> None:
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        source = "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"]
            if cell.get("cell_type") == "code"
        )
        self.assertIn("shutil.rmtree(CANDIDATE_DIR)", source)
        self.assertIn("shutil.make_archive", source)
        self.assertIn("files.download", source)

    def test_python_cells_compile(self) -> None:
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        for index, cell in enumerate(notebook["cells"]):
            if cell.get("cell_type") != "code":
                continue
            source = "".join(cell.get("source", []))
            if source.lstrip().startswith("!"):
                continue
            compile(source, f"notebook-cell-{index}", "exec")

    def test_v3_notebook_is_self_contained_and_trains_only_ratio_two(self) -> None:
        notebook = json.loads(V3_NOTEBOOK.read_text(encoding="utf-8"))
        self.assertEqual(len(notebook["cells"]), 6)
        source = "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"]
            if cell.get("cell_type") == "code"
        )
        for required in (
            "BRANCH = 'main'",
            "GIT_LFS_SKIP_SMUDGE",
            "--include",
            "data/public/guidetwsi-rbar-v1/guidetwsi-rbar-v1.zip",
            "data/public/guidetwsi-rbar-v1/sha256.txt",
            "models/guidetwsi/yolo11n_tactile.pt",
            "artifacts/datasets/station-tactile-v2",
            "artifacts/candidates/tactile-one-class-v3-public4-station1",
            "hashlib.sha256",
            "EXPECTED_CACHE_FILES = 3960",
            "TRAIN_RATIOS = (2,)",
            "build_tactile_v3_dataset.py",
            "train_tactile_v3.py",
            "torch.cuda.is_available",
            "REQUIRED_OUTPUTS",
            "files.download",
        ):
            self.assertIn(required, source)
        for forbidden in (
            "BRANCH = 'codex/model-first-mobile-ready'",
            "files.upload",
            "Upload guidetwsi-rbar-v1.zip",
            "acquire_guidetwsi_subset.py",
            "prepare_guidetwsi_subset.py",
            "evaluate_tactile_candidate.py",
            "data/ground_truth",
            "data/samples",
        ):
            self.assertNotIn(forbidden, source)
        for cell in notebook["cells"]:
            if cell.get("cell_type") == "code":
                self.assertIsNone(cell.get("execution_count"))
                self.assertEqual(cell.get("outputs"), [])

    def test_v4_notebook_has_clean_data_first_training_contract(self) -> None:
        notebook = json.loads(V4_NOTEBOOK.read_text(encoding="utf-8"))
        self.assertEqual(notebook["nbformat"], 4)
        self.assertEqual(len(notebook["cells"]), 6)

        sources = []
        for index, cell in enumerate(notebook["cells"]):
            self.assertEqual(cell.get("cell_type"), "code")
            self.assertIsNone(cell.get("execution_count"))
            self.assertEqual(cell.get("outputs"), [])
            source = "".join(cell.get("source", []))
            compile(source, f"v4-notebook-cell-{index}", "exec")
            sources.append(source)
        source = "\n".join(sources)

        for required in (
            "ultralytics==8.4.138",
            "BRANCH = 'codex/tactile-v4-data-first'",
            "GIT_LFS_SKIP_SMUDGE",
            "--include",
            "data/public/guidetwsi-rbar-v1/guidetwsi-rbar-v1.zip",
            "data/public/guidetwsi-rbar-v1/sha256.txt",
            "models/guidetwsi/yolo11n_tactile.pt",
            "artifacts/datasets/station-tactile-v2/**",
            "hashlib.sha256",
            "PurePosixPath",
            "TRAIN_RATIO = 1",
            "tactile-v4-public1-station1-datafirst",
            "tactile-one-class-v4-public1-station1-datafirst",
            "build_tactile_v3_dataset.py",
            "--protected-manifest",
            "--imgsz",
            "640",
            "torch.cuda.is_available",
            "shutil.rmtree(CANDIDATE_DIR)",
            "REQUIRED_OUTPUTS",
            "shutil.make_archive",
            "files.download",
        ):
            self.assertIn(required, source)

        for forbidden in (
            "data/ground_truth",
            "data/samples",
            "evaluate_tactile_candidate.py",
            "files.upload",
            "threshold",
            "masks",
            "annotations",
        ):
            self.assertNotIn(forbidden, source)
        self.assertEqual(source.count("files.download"), 1)

    def test_v4_notebook_verifies_nonempty_candidate_before_archive(self) -> None:
        notebook = json.loads(V4_NOTEBOOK.read_text(encoding="utf-8"))
        final_source = "".join(notebook["cells"][5].get("source", []))
        for required in (
            "for artifact_name in REQUIRED_OUTPUTS:",
            "artifact_path = CANDIDATE_DIR / artifact_name",
            "not artifact_path.is_file()",
            "artifact_path.is_symlink()",
            "artifact_path.stat().st_size == 0",
        ):
            self.assertIn(required, final_source)

        tree = ast.parse(final_source)
        ordered_calls = []
        for index, statement in enumerate(tree.body):
            value = None
            if isinstance(statement, ast.Expr):
                value = statement.value
            elif isinstance(statement, ast.Assign):
                value = statement.value
            if isinstance(value, ast.Call):
                ordered_calls.append((index, value))

        verifier_calls = [
            (index, call)
            for index, call in ordered_calls
            if isinstance(call.func, ast.Name)
            and call.func.id == "run_script"
            and call.args
            and isinstance(call.args[0], ast.Constant)
            and call.args[0].value == "verify_tactile_candidate.py"
        ]
        archive_calls = [
            (index, call)
            for index, call in ordered_calls
            if isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id == "shutil"
            and call.func.attr == "make_archive"
        ]
        download_calls = [
            (index, call)
            for index, call in ordered_calls
            if isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id == "files"
            and call.func.attr == "download"
        ]
        self.assertEqual(len(verifier_calls), 1)
        self.assertEqual(len(archive_calls), 1)
        self.assertEqual(len(download_calls), 1)
        self.assertEqual(len(verifier_calls[0][1].args), 2)
        self.assertIsInstance(verifier_calls[0][1].args[1], ast.Name)
        self.assertEqual(verifier_calls[0][1].args[1].id, "CANDIDATE_DIR")
        self.assertLess(verifier_calls[0][0], archive_calls[0][0])
        self.assertLess(archive_calls[0][0], download_calls[0][0])

    def test_v4_notebook_isolates_protected_manifest_to_builder(self) -> None:
        notebook = json.loads(V4_NOTEBOOK.read_text(encoding="utf-8"))
        source = "\n".join(
            "".join(cell.get("source", [])) for cell in notebook["cells"]
        )
        tree = ast.parse(source)

        def static_string(node: ast.expr) -> str:
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                return node.value
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
                return static_string(node.left) + static_string(node.right)
            self.fail(f"expected a static string expression, got {ast.dump(node)}")

        manifest_assignments = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name)
                and target.id == "PROTECTED_MANIFEST"
                for target in node.targets
            )
        ]
        self.assertEqual(len(manifest_assignments), 1)
        manifest_expression = manifest_assignments[0].value
        self.assertIsInstance(manifest_expression, ast.Call)
        self.assertIsInstance(manifest_expression.func, ast.Attribute)
        self.assertIsInstance(manifest_expression.func.value, ast.Name)
        self.assertEqual(manifest_expression.func.value.id, "REPO")
        self.assertEqual(manifest_expression.func.attr, "joinpath")
        self.assertFalse(manifest_expression.keywords)
        manifest_parts = [static_string(arg) for arg in manifest_expression.args]
        self.assertEqual(manifest_parts, ["data", "ground_truth", "manifest.csv"])
        self.assertEqual(
            Path("/repo").joinpath(*manifest_parts),
            Path("/repo/data/ground_truth/manifest.csv"),
        )

        manifest_loads = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Name)
            and node.id == "PROTECTED_MANIFEST"
            and isinstance(node.ctx, ast.Load)
        ]
        builder_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "run_script"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == "build_tactile_v3_dataset.py"
        ]
        self.assertEqual(len(builder_calls), 1)
        protected_flags = [
            index
            for index, argument in enumerate(builder_calls[0].args)
            if isinstance(argument, ast.Constant)
            and argument.value == "--protected-manifest"
        ]
        self.assertEqual(len(protected_flags), 1)
        protected_value = builder_calls[0].args[protected_flags[0] + 1]
        self.assertEqual(len(manifest_loads), 1)
        self.assertIs(protected_value, manifest_loads[0])

        script_names = [
            node.args[0].value
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "run_script"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ]
        self.assertFalse(any(name.startswith("evaluate_") for name in script_names))
        string_literals = [
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        ]
        self.assertNotIn("evaluate_tactile_candidate.py", string_literals)
        self.assertFalse(
            any("threshold" in literal.casefold() for literal in string_literals)
        )

    def test_v4_notebook_lfs_include_is_exact_allowlist(self) -> None:
        notebook = json.loads(V4_NOTEBOOK.read_text(encoding="utf-8"))
        clone_source = "".join(notebook["cells"][1].get("source", []))
        self.assertEqual(
            _parse_static_lfs_include(clone_source),
            (
                "data/public/guidetwsi-rbar-v1/guidetwsi-rbar-v1.zip",
                "data/public/guidetwsi-rbar-v1/sha256.txt",
                "models/guidetwsi/yolo11n_tactile.pt",
                "artifacts/datasets/station-tactile-v2/**",
            ),
        )


if __name__ == "__main__":
    unittest.main()
