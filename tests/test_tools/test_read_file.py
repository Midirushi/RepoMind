import tempfile
import os
from agent.tools.read_file import ReadFileTool


def test_read_existing_file():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write("line1\nline2\nline3\n")
        path = f.name
    
    tool = ReadFileTool()
    result = tool.execute(file_path=path)
    assert result.success is True
    assert "1→line1" in result.output
    assert "2→line2" in result.output
    os.unlink(path)


def test_read_file_not_found():
    tool = ReadFileTool()
    result = tool.execute(file_path="/nonexistent/file.py")
    assert result.success is False
    assert "File not found" in (result.error or "")


def test_read_with_line_range():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write("a\nb\nc\nd\n")
        path = f.name
    
    tool = ReadFileTool()
    result = tool.execute(file_path=path, start_line=2, end_line=3)
    assert result.success is True
    assert "2→b" in result.output
    assert "3→c" in result.output
    assert "a" not in result.output
    os.unlink(path)