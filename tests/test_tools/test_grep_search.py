import tempfile
import os
from agent.tools.grep_search import GrepSearchTool


def test_grep_find_pattern():
    with tempfile.TemporaryDirectory() as tmpdir:
        with open(os.path.join(tmpdir, "test.py"), "w") as f:
            f.write("def hello():\n    pass\n")
        
        tool = GrepSearchTool()
        result = tool.execute(pattern="def hello", path=tmpdir)
        assert result.success is True
        assert "def hello" in result.output


def test_grep_no_matches():
    with tempfile.TemporaryDirectory() as tmpdir:
        with open(os.path.join(tmpdir, "test.py"), "w") as f:
            f.write("x = 1\n")
        
        tool = GrepSearchTool()
        result = tool.execute(pattern="nonexistent", path=tmpdir)
        assert result.success is True
        assert "No matches found" in result.output