from agent.harness.safety import SafetyPolicy, SandboxExecutor


def test_safety_policy_blocks_dangerous():
    policy = SafetyPolicy()
    allowed, msg = policy.check_command("rm -rf /")
    assert allowed is False
    assert "blocked" in msg.lower()


def test_safety_policy_allows_safe():
    policy = SafetyPolicy()
    allowed, msg = policy.check_command("echo hello")
    assert allowed is True
    assert msg == "OK"


def test_safety_policy_blocks_fork_bomb():
    policy = SafetyPolicy()
    allowed, msg = policy.check_command(":(){ :|:& };:")
    assert allowed is False


def test_safety_path_restrictions():
    policy = SafetyPolicy(allowed_paths=["/tmp"])
    allowed, msg = policy.check_path("/tmp/test.py")
    assert allowed is True
    
    allowed, msg = policy.check_path("/etc/passwd")
    assert allowed is False


def test_sanitize_output():
    policy = SafetyPolicy()
    output = "api_key=secret123\npassword=mypass"
    sanitized = policy.sanitize_output(output)
    assert "secret123" not in sanitized
    assert "mypass" not in sanitized
    assert "[REDACTED]" in sanitized


def test_sandbox_validate_command():
    sandbox = SandboxExecutor()
    result = sandbox.validate_shell_command("rm -rf /")
    assert result.success is False
    
    result = sandbox.validate_shell_command("ls -la")
    assert result.success is True


def test_sandbox_validate_path():
    sandbox = SandboxExecutor(SafetyPolicy(allowed_paths=["/tmp"]))
    result = sandbox.validate_file_access("/tmp/file.txt")
    assert result.success is True
    
    result = sandbox.validate_file_access("/etc/passwd")
    assert result.success is False