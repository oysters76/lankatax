"""Resolve the Hatchet dashboard URL and tenant for job links.

Hatchet Cloud tokens carry both the API address and the tenant id, so the two
dashboard settings are only needed when they differ from the token's values
(for example, a self-hosted UI). A partial explicit pair is treated as a
misconfiguration rather than mixed with token values.
"""

from __future__ import annotations

import dataclasses

from hatchet_sdk.token import get_addresses_from_jwt, get_tenant_id_from_jwt
from pydantic import SecretStr

__all__ = ["DashboardLocation", "resolve_dashboard_location"]


@dataclasses.dataclass(frozen=True, slots=True)
class DashboardLocation:
    base_url: str
    tenant_id: str


def resolve_dashboard_location(
    *,
    configured_url: str | None,
    configured_tenant: str | None,
    token: SecretStr | None,
) -> DashboardLocation | None:
    """Return the dashboard base URL and tenant, or ``None`` when unknown.

    Explicit configuration wins only when both values are set. Otherwise the
    values are derived from the worker token, which is how Hatchet Cloud
    addresses its UI. Tokens that are not JWTs (older self-hosted tokens) fall
    back to ``None`` instead of raising from the job-detail endpoint.
    """
    if configured_url and configured_tenant:
        return DashboardLocation(
            base_url=configured_url.rstrip("/"),
            tenant_id=configured_tenant,
        )
    if configured_url or configured_tenant:
        return None
    if token is None:
        return None

    token_value = token.get_secret_value().strip()
    if not token_value:
        return None

    try:
        base_url, _ = get_addresses_from_jwt(token_value)
        tenant_id = get_tenant_id_from_jwt(token_value)
    except ValueError:
        # Token parsing is best-effort: a malformed or opaque token must not
        # break job responses, and the caller simply omits the dashboard link.
        return None

    if not base_url or not tenant_id:
        return None
    return DashboardLocation(base_url=base_url.rstrip("/"), tenant_id=tenant_id)
