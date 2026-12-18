import pytest

from edgecoder.mcp_client import OutboundBlocked, _parse, check_outbound, load_denylist


def test_denylist_parsing(tmp_path):
    p = tmp_path / "deny.txt"
    p.write_text("# comment\nSecret Method  # trailing\n\nkeep-set X\n")
    assert load_denylist(p) == ["secret method", "keep-set x"]
    assert load_denylist(tmp_path / "missing.txt") == []


def test_check_outbound_blocks_terms_and_long_text():
    deny = ["secret method"]
    check_outbound({"repoName": "vllm-project/vllm", "question": "where is fused_moe?"}, deny)
    with pytest.raises(OutboundBlocked):
        check_outbound({"q": {"nested": ["uses the SECRET METHOD for routing"]}}, deny)
    with pytest.raises(OutboundBlocked):
        check_outbound({"q": "x" * 501}, [])


def test_parse_json_and_sse():
    assert _parse('{"result": 1}') == {"result": 1}
    assert _parse('event: message\ndata: {"result": 2}\n\n') == {"result": 2}
