from __future__ import annotations

import pytest

from lankatax_ai.backend.api.client_ip import is_verified_proxy, resolve_client_ip

pytestmark = pytest.mark.unit


def test_direct_peer_wins_and_forwarded_header_is_ignored():
    assert resolve_client_ip("203.0.113.9", "1.2.3.4", []) == "203.0.113.9"
    assert resolve_client_ip("203.0.113.9", "1.2.3.4", ["10.0.0.0/8"]) == "203.0.113.9"


def test_trusted_proxy_uses_the_rightmost_untrusted_address():
    assert (
        resolve_client_ip("10.0.0.2", "203.0.113.9, 198.51.100.7", ["10.0.0.0/8"]) == "198.51.100.7"
    )


def test_multiple_trusted_proxies_are_skipped():
    assert resolve_client_ip("10.0.0.2", "198.51.100.7, 10.1.2.3", ["10.0.0.0/8"]) == "198.51.100.7"


def test_all_forwarded_entries_trusted_falls_back_to_the_first():
    assert resolve_client_ip("10.0.0.2", "10.1.1.1, 10.2.2.2", ["10.0.0.0/8"]) == "10.1.1.1"


def test_invalid_forwarded_entries_are_ignored():
    assert (
        resolve_client_ip("10.0.0.2", "not-an-ip, 198.51.100.7", ["10.0.0.0/8"]) == "198.51.100.7"
    )


def test_invalid_trusted_proxy_entries_are_ignored():
    assert resolve_client_ip("10.0.0.2", "198.51.100.7", ["nonsense"]) == "10.0.0.2"


def test_missing_peer_is_anonymous():
    assert resolve_client_ip(None, None, []) == "anonymous"


def test_verified_proxy_needs_a_configured_matching_secret():
    assert is_verified_proxy("s3cret", "s3cret") is True
    assert is_verified_proxy("wrong", "s3cret") is False
    assert is_verified_proxy(None, "s3cret") is False
    assert is_verified_proxy("s3cret", None) is False
    assert is_verified_proxy("", "") is False


def test_proxy_client_ip_wins_over_peer_and_forwarded_header():
    assert (
        resolve_client_ip("10.0.0.2", "1.2.3.4", ["10.0.0.0/8"], proxy_client_ip="198.51.100.7")
        == "198.51.100.7"
    )


def test_invalid_proxy_client_ip_falls_back_to_the_peer():
    assert resolve_client_ip("203.0.113.9", None, [], proxy_client_ip="not-an-ip") == "203.0.113.9"
