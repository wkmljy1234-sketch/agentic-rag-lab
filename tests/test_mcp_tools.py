import pytest

from agentic_rag_lab.mcp_server import _safe_calculator


def test_calculator_handles_precedence_and_rejects_code_execution():
    assert _safe_calculator("2 + 3 * 4") == 14.0
    assert _safe_calculator("-(2.5 + 1.5) / 2") == -2.0
    with pytest.raises(ValueError):
        _safe_calculator("__import__('os').system('echo unsafe')")
    with pytest.raises(ValueError):
        _safe_calculator("2 ** 100")
