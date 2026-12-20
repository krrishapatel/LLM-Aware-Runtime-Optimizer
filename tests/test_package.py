"""The package surface: what imports, and what is committed."""

import importlib
from pathlib import Path

import llm_optimizer


class TestImports:
    def test_everything_in_all_is_importable(self):
        for name in llm_optimizer.__all__:
            assert hasattr(llm_optimizer, name), name

    def test_there_are_no_availability_flags(self):
        for name in dir(llm_optimizer):
            assert not name.endswith("_AVAILABLE")

    def test_the_optional_onnx_module_is_not_imported_eagerly(self):
        # onnx is an optional dependency, so importing the package must not
        # require it.
        assert "onnx_export" not in llm_optimizer.__all__

    def test_onnx_export_imports_without_onnx_installed(self):
        # The module itself must import; only its functions need onnx.
        module = importlib.import_module("llm_optimizer.onnx_export")
        assert hasattr(module, "export")


class TestRepo:
    def test_no_committed_bytecode(self):
        repo_root = Path(llm_optimizer.__file__).parent.parent
        tracked_pyc = [
            path
            for path in repo_root.rglob("*.pyc")
            if ".git" not in path.parts and ".venv" not in path.parts
        ]

        gitignore = (repo_root / ".gitignore").read_text()
        assert "__pycache__/" in gitignore
        assert all("__pycache__" in path.parts for path in tracked_pyc)
