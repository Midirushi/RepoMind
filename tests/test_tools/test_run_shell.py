from agent.tools.run_shell import RunShellTool


def test_run_shell_echo():
    tool = RunShellTool()
    result = tool.execute(command="echo hello")
    assert result.success is True
    assert "hello" in result.output


def test_run_shell_dangerous_blocked():
    tool = RunShellTool()
    result = tool.execute(command="rm -rf /tmp/test")
    assert result.success is False
    assert "blocked" in (result.error or "").lower()


def test_run_shell_invalid_command():
    tool = RunShellTool()
    result = tool.execute(command="not_a_real_command_12345")
    assert result.success is False