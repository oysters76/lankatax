from __future__ import annotations

import jwt
import pytest
from pydantic import SecretStr

from lankatax_ai.backend.jobs.dashboard import resolve_dashboard_location

pytestmark = pytest.mark.unit

TENANT_ID = "ddd5e8d4-4701-499e-9b9e-ac3ad80f5581"
SERVER_URL = "https://cloud-shard-2.us-west-2.onhatchet.run"


def _cloud_token() -> str:
    return jwt.encode(
        {
            "sub": TENANT_ID,
            "server_url": SERVER_URL,
            "grpc_broadcast_address": "grpc.example.test:443",
        },
        "x" * 32,
        algorithm="HS256",
    )


def test_explicit_pair_wins() -> None:
    location = resolve_dashboard_location(
        configured_url="https://dashboard.example.test/",
        configured_tenant="configured-tenant",
        token=SecretStr(_cloud_token()),
    )

    assert location is not None
    assert location.base_url == "https://dashboard.example.test"
    assert location.tenant_id == "configured-tenant"


def test_partial_explicit_pair_is_not_mixed_with_token_values() -> None:
    location = resolve_dashboard_location(
        configured_url="https://dashboard.example.test",
        configured_tenant=None,
        token=SecretStr(_cloud_token()),
    )

    assert location is None


def test_derives_from_cloud_token() -> None:
    location = resolve_dashboard_location(
        configured_url=None,
        configured_tenant=None,
        token=SecretStr(_cloud_token()),
    )

    assert location is not None
    assert location.base_url == SERVER_URL
    assert location.tenant_id == TENANT_ID


def test_no_token_returns_none() -> None:
    assert (
        resolve_dashboard_location(
            configured_url=None,
            configured_tenant=None,
            token=None,
        )
        is None
    )


@pytest.mark.parametrize("token", ["", "   ", "not-a-jwt", "a.b.c"])
def test_unparseable_token_returns_none(token: str) -> None:
    assert (
        resolve_dashboard_location(
            configured_url=None,
            configured_tenant=None,
            token=SecretStr(token),
        )
        is None
    )
