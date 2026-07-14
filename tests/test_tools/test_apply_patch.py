import tempfile
import os
from agent.tools.apply_patch import ApplyPatchTool


def test_apply_patch_success():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write("def old():\n    pass\n")
        path = f.name
    
    tool = ApplyPatchTool()
    result = tool.execute(
        file_path=path,
        old_content="def old():\n    pass",
        new_content="def new():\n    return 42",
    )
    assert result.success is True
    
    with open(path) as f:
        content = f.read()
    assert "def new():" in content
    os.unlink(path)


def test_apply_patch_file_not_found():
    tool = ApplyPatchTool()
    result = tool.execute(
        file_path="/nonexistent.py",
        old_content="a",
        new_content="b",
    )
    assert result.success is False
    assert "File not found" in (result.error or "")


def test_apply_patch_old_content_missing():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write("def foo(): pass\n")
        path = f.name
    
    tool = ApplyPatchTool()
    result = tool.execute(
        file_path=path,
        old_content="def bar():",
        new_content="def baz():",
    )
    assert result.success is False
    assert "Old content not found" in (result.error or "")
    os.unlink(path)