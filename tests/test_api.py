"""API adapter tests.

Every test runs the real routers and the real service functions; only the outer
adapters (retriever, cache, analytics, stats, database session) are fakes. No
database, network or ``.env`` is involved.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import jwt
import pytest
from fastapi.testclient import TestClient
from pwdlib import PasswordHash
from pydantic import SecretStr

from lankatax_ai.backend.analytics.types import StatsSnapshot
from lankatax_ai.backend.api import create_app
from lankatax_ai.backend.api.deps import ApiDeps
from lankatax_ai.backend.api.security import AuthConfig
from lankatax_ai.backend.cache.types import CacheStats
from lankatax_ai.backend.chat import AnswerDraft
from lankatax_ai.backend.chat.progress import report
from lankatax_ai.backend.config import Settings, settings
from lankatax_ai.backend.documents import ScrapeStatusRecord
from lankatax_ai.backend.guardrails import (
    GuardrailReason,
    QuotaLimiter,
    RateLimitRule,
)
from lankatax_ai.backend.ingestion.types import IngestionStatus
from lankatax_ai.backend.memory import InMemoryConversationStore, Turn
from lankatax_ai.backend.rag.evidence import Evidence
from lankatax_ai.backend.rag.types import RetrievalResult
from lankatax_ai.backend.services.ask import AskDeps
from lankatax_ai.backend.services.cache import CacheDeps
from lankatax_ai.backend.services.errors import NotFoundError, UpstreamError
from lankatax_ai.backend.services.ingest import IngestDeps
from lankatax_ai.backend.services.jobs import (
    JobDeps,
    JobDetails,
    JobFilter,
    JobReceipt,
    JobRequest,
    JobStatus,
    JobSummary,
    JobType,
)
from lankatax_ai.backend.services.scrape import ScrapeDeps
from lankatax_ai.backend.services.search import SearchDeps
from lankatax_ai.backend.services.stats import StatsDeps
from lankatax_ai.backend.types import SearchMode, SearchSource

pytestmark = pytest.mark.unit

USERNAME = "admin"
PASSWORD = "secret"
SECRET = "test-secret-key-for-the-lankatax-api-0123456789"
TOKEN_URL = "/api/v1/auth/token"
ASK_URL = "/api/v1/ask"
JOBS_URL = "/api/v1/jobs"
SCRAPE_URL = "/api/v1/scrape"
INGEST_URL = "/api/v1/ingest"
PIPELINE_REFRESH_URL = "/api/v1/pipeline/refresh"

AUTH = AuthConfig(
    username=USERNAME,
    password_hash=PasswordHash.recommended().hash(PASSWORD),
    secret=SECRET,
    expire_minutes=30,
)

EXPECTED_ACTIONS = {
    "token",
    "ask",
    "search",
    "stats",
    "cache_stats",
    "cache_clear",
    "cache_expire",
    "ingest",
    "ingest_status",
    "scrape",
    "scrape_urls",
    "scrape_status",
    "pipeline_refresh",
    "jobs",
    "health",
    "docs",
}

#: Job, scrape, ingest and refresh routes; all of them require a bearer token.
#: They replaced the 501 stubs, so the stub test became this missing-token check.
PROTECTED_ROUTES = [
    ("POST", INGEST_URL),
    ("GET", f"{INGEST_URL}/status"),
    ("GET", f"{SCRAPE_URL}/urls"),
    ("POST", SCRAPE_URL),
    ("GET", f"{SCRAPE_URL}/status"),
    ("POST", PIPELINE_REFRESH_URL),
    ("GET", JOBS_URL),
    ("POST", JOBS_URL),
    ("GET", f"{JOBS_URL}/run-1"),
    ("POST", f"{JOBS_URL}/run-1/cancel"),
    ("POST", f"{JOBS_URL}/run-1/replay"),
]


class _FakeSession:
    async def execute(self, statement: Any) -> None:
        return None

    async def commit(self) -> None:
        return None


class _BrokenSessionFactory:
    """A session factory that fails on connection, for the health test."""

    def __call__(self) -> Any:
        raise RuntimeError("database is down")


@asynccontextmanager
async def _session_factory() -> AsyncIterator[_FakeSession]:
    yield _FakeSession()


def _result() -> RetrievalResult:
    return RetrievalResult(
        chunk_id=uuid4(),
        document_id=uuid4(),
        content="PAYE is withheld by the employer.",
        score=0.91,
        vector_score=0.88,
        keyword_score=0.72,
        metadata={
            "from_url": "https://www.ird.gov.lk/paye",
            "document_title": "PAYE guide",
            "document_kind": "pdf",
            "order": 0,
            "page_start": 7,
            "page_end": 8,
        },
        embedding=[0.1, 0.2, 0.3],
    )


class _FakeAnswerGraph:
    def __init__(self, state: dict[str, Any] | None = None) -> None:
        self.state = state or _ask_state()
        self.calls: list[dict[str, Any]] = []

    async def ainvoke(self, state: Any) -> Any:
        self.calls.append(dict(state))
        return {**state, **self.state}


class _FailingGraph:
    async def ainvoke(self, state: Any) -> Any:
        raise UpstreamError("provider down")


class _ExplodingGraph:
    async def ainvoke(self, state: Any) -> Any:
        raise RuntimeError("provider exploded")


class _SlowGraph:
    async def ainvoke(self, state: Any) -> Any:
        await asyncio.sleep(0.05)
        return dict(state)


class _BrokenStore(InMemoryConversationStore):
    async def create(self, *, fingerprint: str) -> str:
        raise RuntimeError("database down")


def _ask_state(**overrides: Any) -> dict[str, Any]:
    state = {
        "question": "How is PAYE withheld?",
        "answer": "Employers withhold it monthly [1].",
        "refused": False,
        "reason": None,
        "draft": AnswerDraft(
            answer="Employers withhold it monthly [1].",
            follow_up_questions=[
                "When is PAYE due?",
                "How do I file PAYE?",
            ],
            conversation_title="PAYE withholding rules",
        ),
        "evidence": Evidence((_result(),)),
        "timings": {"answer": 3},
        "usage": {"llm_calls": 2},
    }
    return state | overrides


class _FakeEmbeddings:
    async def aembed_query(self, text: str) -> list[float]:
        return [0.1, 0.2, 0.3]


class _FakeRetriever:
    def __init__(self, error: Exception | None = None) -> None:
        self._error = error

    async def search(self, query, *, mode, top_k, candidate_k=None, filters, include_embeddings):
        if self._error is not None:
            raise self._error
        return [_result()][:top_k]


class _FakeExpander:
    async def expand(self, query: str) -> list[str]:
        return [f"{query} (expanded)"]


class _FakeReranker:
    async def rerank(self, query, results, *, top_k):
        return results[:top_k]


class _FakeCache:
    async def get(self, query_text, query_embedding):
        return None

    async def put(self, query_text, query_embedding, results) -> None:
        return None


class _FakeAnalytics:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    async def log_search(self, **event: Any) -> None:
        self.events.append(event)


class _FakeStatsReader:
    async def snapshot(self, *, threshold: float) -> StatsSnapshot:
        return StatsSnapshot(
            total_queries=4,
            avg_latency_ms=12.5,
            avg_top_score=0.8,
            cache_hit_count=1,
            multi_query_count=2,
            hit_count=3,
            no_result_queries=["unmatched query"],
        )


class _FakeCacheAdmin:
    async def get_stats(self) -> CacheStats:
        return CacheStats(
            total_entries=7,
            total_hits=21,
            hit_rate=0.75,
            oldest_entry_hours=5.5,
        )

    async def clear(self) -> int:
        return 7

    async def invalidate_expired(self) -> int:
        return 2


class _FakeRegistry:
    def __init__(self) -> None:
        self.warnings: list[str] = []

    def get_all(self) -> list:
        return []


class _FakeScrapeStore:
    async def scrape_status(self) -> ScrapeStatusRecord:
        now = datetime.now(UTC)
        return ScrapeStatusRecord(total=2, recent=1, first_scrape=now, last_scrape=now)


class _FakeIngestRepository:
    async def status(self) -> IngestionStatus:
        return IngestionStatus(total_documents=3, pending=1, ingested=2)


async def _fake_finalizer(run_id: str | None = None) -> int:
    return 1


class _FakeJobGateway:
    async def enqueue(self, request: JobRequest) -> JobReceipt:
        return JobReceipt(run_id="run-1")

    async def list_jobs(self, filters: JobFilter) -> list[JobSummary]:
        return []

    async def get(self, run_id: str) -> JobDetails:
        if run_id != "run-1":
            raise NotFoundError("job not found")
        return JobDetails(
            id="run-1",
            type=JobType.pipeline_refresh,
            status=JobStatus.succeeded,
            created_at=datetime.now(UTC),
            started_at=datetime.now(UTC),
            finished_at=datetime.now(UTC),
            duration_ms=1000,
            input={"full": True},
            output={"saved": 1},
        )

    async def status(self, run_id: str) -> JobStatus:
        return JobStatus.queued

    async def cancel(self, run_id: str) -> None:
        return None

    async def replay(self, run_id: str) -> None:
        return None


@dataclasses.dataclass(frozen=True, slots=True)
class _Harness:
    deps: ApiDeps
    analytics: _FakeAnalytics


def _harness(
    *,
    session_factory: Any = _session_factory,
    retriever_error: Exception | None = None,
    ask_graph: Any = None,
    ask_limiter: Any = None,
    ask_store: Any = None,
    ask_graph_factory: Any = None,
) -> _Harness:
    analytics = _FakeAnalytics()
    ask_graph = ask_graph if ask_graph is not None else _FakeAnswerGraph()
    ask_store = ask_store if ask_store is not None else InMemoryConversationStore()
    graph_factory = (
        ask_graph_factory if ask_graph_factory is not None else (lambda options: ask_graph)
    )
    deps = ApiDeps(
        session_factory=session_factory,
        ask=AskDeps(
            graph_factory=graph_factory,
            conversation_store=ask_store,
            rate_limiter=ask_limiter or QuotaLimiter([RateLimitRule(100, 60)]),
        ),
        search=SearchDeps(
            embeddings=_FakeEmbeddings(),
            retriever_factory=lambda session, options: _FakeRetriever(retriever_error),
            expander_factory=lambda provider: _FakeExpander(),
            reranker_factory=lambda provider, threshold: _FakeReranker(),
            cache_factory=lambda session: _FakeCache(),
            analytics_factory=lambda session: analytics,
        ),
        stats=StatsDeps(
            reader_factory=lambda session: _FakeStatsReader(),
            no_result_threshold=1.0,
        ),
        cache=CacheDeps(admin_factory=lambda session: _FakeCacheAdmin()),
        jobs=JobDeps(gateway=_FakeJobGateway()),
        scrape=ScrapeDeps(
            registry=_FakeRegistry(),  # type: ignore[arg-type]
            crawler_factory=lambda: None,  # type: ignore[arg-type,return-value]
            store_factory=lambda _session: _FakeScrapeStore(),  # type: ignore[arg-type]
        ),
        ingest=IngestDeps(
            repository_factory=lambda _session: _FakeIngestRepository(),  # type: ignore[arg-type]
            embeddings=_FakeEmbeddings(),
            embedding_batch_max_tokens=8000,
            corpus_finalizer=_fake_finalizer,
        ),
        auth=AUTH,
    )
    return _Harness(deps=deps, analytics=analytics)


@pytest.fixture
def harness() -> _Harness:
    return _harness()


@pytest.fixture
def client(harness: _Harness) -> TestClient:
    return TestClient(create_app(api_deps=harness.deps, auth_config=AUTH, docs_require_auth=True))


@pytest.fixture
def open_client() -> TestClient:
    return TestClient(
        create_app(api_deps=_harness().deps, auth_config=AUTH, docs_require_auth=False)
    )


def _login(client: TestClient) -> str:
    response = client.post(TOKEN_URL, data={"username": USERNAME, "password": PASSWORD})
    assert response.status_code == 200, response.text
    return response.json()["access_token"]


def _auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _mint(**claims: Any) -> str:
    now = datetime.now(UTC)
    payload: dict[str, Any] = {
        "sub": USERNAME,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=5)).timestamp()),
        "typ": "access",
    }
    payload.update(claims)
    return jwt.encode(payload, SECRET, algorithm="HS256")


def _follow(client: TestClient, target: dict[str, Any], token: str | None = None) -> int:
    headers = _auth(token) if token else {}
    response = client.request(target["method"], target["href"], headers=headers)
    return response.status_code


def test_service_root_links_resolve(client: TestClient) -> None:
    body = client.get("/").json()

    assert set(body["links"]) == {"api_root", "health", "docs", "openapi"}
    for target in body["links"].values():
        assert _follow(client, target) not in (404, 405)


def test_health_reports_the_database(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert set(response.json()["links"]) == {"self", "api_root"}


def test_health_reports_an_outage() -> None:
    harness = _harness(session_factory=_BrokenSessionFactory())
    client = TestClient(create_app(api_deps=harness.deps, auth_config=AUTH))

    response = client.get("/health")

    assert response.status_code == 503
    assert response.json()["code"] == "unavailable"
    assert response.json()["links"]["api_root"]["href"].endswith("/api/v1")


def test_api_root_advertises_every_action(client: TestClient) -> None:
    body = client.get("/api/v1").json()

    assert set(body["links"]) == EXPECTED_ACTIONS
    for target in body["links"].values():
        assert _follow(client, target) not in (404, 405)


def test_api_root_marks_public_and_guarded_links(client: TestClient) -> None:
    links = client.get("/api/v1").json()["links"]

    assert links["ask"]["available"] is True
    assert links["ask"]["auth_required"] is False
    for key in ("search", "stats", "cache_stats", "ingest", "jobs", "docs"):
        assert links[key]["auth_required"] is True
    assert links["cache_clear"]["method"] == "DELETE"
    assert links["cache_expire"]["method"] == "POST"


def test_login_issues_a_bearer_token(client: TestClient) -> None:
    response = client.post(TOKEN_URL, data={"username": USERNAME, "password": PASSWORD})

    assert response.status_code == 200
    body = response.json()
    assert body["token_type"] == "bearer"
    assert body["expires_in"] == 30 * 60
    assert {"self", "api_root", "search"} <= set(body["links"])


def test_login_failures_are_indistinguishable(client: TestClient) -> None:
    wrong_password = client.post(TOKEN_URL, data={"username": USERNAME, "password": "nope"})
    unknown_user = client.post(TOKEN_URL, data={"username": "nobody", "password": PASSWORD})

    assert wrong_password.status_code == 401
    assert unknown_user.status_code == 401
    assert wrong_password.json() == unknown_user.json()
    assert wrong_password.headers["www-authenticate"] == "Bearer"
    assert wrong_password.json()["links"]["token"]["method"] == "POST"


def test_protected_routes_require_a_token(client: TestClient) -> None:
    response = client.get("/api/v1/stats")

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert set(response.json()["links"]) == {"api_root", "token"}


def test_a_valid_token_opens_protected_routes(client: TestClient) -> None:
    token = _login(client)

    for path in ("/api/v1/stats", "/api/v1/cache"):
        assert client.get(path, headers=_auth(token)).status_code == 200


def test_invalid_tokens_are_rejected(client: TestClient) -> None:
    expired = _mint(exp=int((datetime.now(UTC) - timedelta(minutes=1)).timestamp()))
    tokens = [_mint() + "x", expired, _mint(typ="refresh")]

    for token in tokens:
        assert client.get("/api/v1/stats", headers=_auth(token)).status_code == 401


def test_docs_are_guarded(client: TestClient) -> None:
    token = _login(client)

    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 401
        assert client.get(path, headers=_auth(token)).status_code == 200


def test_openapi_schema_hides_the_docs_routes(client: TestClient) -> None:
    token = _login(client)
    schema = client.get("/openapi.json", headers=_auth(token)).json()

    assert "/docs" not in schema["paths"]
    assert "/openapi.json" not in schema["paths"]
    assert "/api/v1/search" in schema["paths"]


def test_open_docs_mode(open_client: TestClient) -> None:
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert open_client.get(path).status_code == 200

    links = open_client.get("/api/v1").json()["links"]
    assert links["docs"]["auth_required"] is False


@pytest.mark.parametrize(("method", "path"), PROTECTED_ROUTES)
def test_protected_routes_need_a_token(client: TestClient, method: str, path: str) -> None:
    response = client.request(method, path)

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_ask_is_public_and_returns_an_answer_with_citations(
    client: TestClient,
) -> None:
    response = client.post(ASK_URL, json={"question": "How is PAYE withheld?"})

    assert response.status_code == 200
    body = response.json()
    assert body["refused"] is False
    assert body["answer"] == "Employers withhold it monthly [1]."
    assert body["citations"][0]["title"] == "PAYE guide"
    assert body["citations"][0]["url"] == "https://www.ird.gov.lk/paye"
    assert body["citations"][0]["page_start"] == 7
    assert body["citations"][0]["page_end"] == 8
    assert body["usage"]["llm_calls"] == 2
    assert body["usage"]["retrieved_chunks"] == 1
    assert body["follow_up_questions"] == ["When is PAYE due?", "How do I file PAYE?"]
    assert body["conversation_title"] == "PAYE withholding rules"
    assert body["conversation_id"]
    assert body["links"]["self"]["href"].endswith(ASK_URL)
    assert body["links"]["search"]["method"] == "POST"


def test_ask_omits_evidence_unless_requested(client: TestClient) -> None:
    response = client.post(ASK_URL, json={"question": "How is PAYE withheld?"})

    assert response.status_code == 200
    assert response.json()["evidence"] is None


def test_ask_returns_the_retrieved_evidence_on_request(client: TestClient) -> None:
    response = client.post(
        ASK_URL,
        json={"question": "How is PAYE withheld?", "include_evidence": True},
    )

    assert response.status_code == 200
    evidence = response.json()["evidence"]
    assert len(evidence) == 1
    assert evidence[0]["content"] == "PAYE is withheld by the employer."
    assert evidence[0]["title"] == "PAYE guide"
    assert evidence[0]["url"] == "https://www.ird.gov.lk/paye"
    assert evidence[0]["score"] == pytest.approx(0.91)
    assert evidence[0]["page_start"] == 7
    assert evidence[0]["page_end"] == 8
    assert evidence[0]["chunk_id"]
    assert evidence[0]["document_id"]


def test_ask_refusal_is_a_200_with_a_reason() -> None:
    graph = _FakeAnswerGraph(
        _ask_state(
            answer="I can only answer questions about Sri Lankan taxation.",
            refused=True,
            reason=GuardrailReason.off_topic,
            draft=None,
            evidence=Evidence(),
        )
    )
    harness = _harness(ask_graph=graph)
    client = TestClient(create_app(api_deps=harness.deps, auth_config=AUTH))

    response = client.post(ASK_URL, json={"question": "Weather?"})

    assert response.status_code == 200
    body = response.json()
    assert body["refused"] is True
    assert body["reason"] == "off_topic"
    assert body["citations"] == []
    assert body["follow_up_questions"] == []
    assert body["conversation_title"] == ""


def test_ask_rejects_a_blank_question(client: TestClient) -> None:
    response = client.post(ASK_URL, json={"question": "   "})

    assert response.status_code == 422
    assert response.json()["code"] == "validation_error"


def test_ask_rejects_client_supplied_fingerprints(client: TestClient) -> None:
    response = client.post(ASK_URL, json={"question": "PAYE?", "fingerprint": "spoof"})

    assert response.status_code == 422
    assert response.json()["code"] == "validation_error"


def test_ask_rejects_an_overlong_question(client: TestClient) -> None:
    response = client.post(ASK_URL, json={"question": "x" * 2001})

    assert response.status_code == 422


def test_ask_accepts_a_temperature(client: TestClient) -> None:
    response = client.post(ASK_URL, json={"question": "PAYE?", "temperature": 0.7})

    assert response.status_code == 200


def test_ask_rejects_an_out_of_range_temperature(client: TestClient) -> None:
    response = client.post(ASK_URL, json={"question": "PAYE?", "temperature": 2.5})

    assert response.status_code == 422
    assert response.json()["code"] == "validation_error"


def test_ask_passes_temperature_downstream() -> None:
    captured: list[float] = []

    def factory(options: Any) -> Any:
        captured.append(options.temperature)
        return _FakeAnswerGraph()

    harness = _harness(ask_graph_factory=factory)
    client = TestClient(create_app(api_deps=harness.deps, auth_config=AUTH))

    response = client.post(ASK_URL, json={"question": "PAYE?", "temperature": 0.7})

    assert response.status_code == 200
    assert captured == [0.7]


def test_ask_rate_limit_returns_retry_after() -> None:
    harness = _harness(ask_limiter=QuotaLimiter([RateLimitRule(1, 60)]))
    client = TestClient(create_app(api_deps=harness.deps, auth_config=AUTH))

    first = client.post(ASK_URL, json={"question": "first"})
    second = client.post(ASK_URL, json={"question": "second"})

    assert first.status_code == 200
    assert second.status_code == 429
    assert second.json()["code"] == "rate_limited"
    assert int(second.headers["retry-after"]) >= 1


PROXY_SECRET = "proxy-secret-for-tests"


def _proxied(client_ip: str, secret: str = PROXY_SECRET) -> dict[str, str]:
    return {"X-LankaTax-Proxy-Secret": secret, "X-LankaTax-Client-IP": client_ip}


def test_ask_rate_limits_each_client_named_by_the_verified_proxy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "ask_proxy_secret", SecretStr(PROXY_SECRET))
    harness = _harness(ask_limiter=QuotaLimiter([RateLimitRule(1, 60)]))
    client = TestClient(create_app(api_deps=harness.deps, auth_config=AUTH))

    first = client.post(ASK_URL, json={"question": "q"}, headers=_proxied("198.51.100.1"))
    other = client.post(ASK_URL, json={"question": "q"}, headers=_proxied("198.51.100.2"))
    again = client.post(ASK_URL, json={"question": "q"}, headers=_proxied("198.51.100.1"))

    assert first.status_code == 200
    assert other.status_code == 200
    assert again.status_code == 429


def test_ask_ignores_the_client_ip_header_without_the_right_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "ask_proxy_secret", SecretStr(PROXY_SECRET))
    harness = _harness(ask_limiter=QuotaLimiter([RateLimitRule(1, 60)]))
    client = TestClient(create_app(api_deps=harness.deps, auth_config=AUTH))

    first = client.post(ASK_URL, json={"question": "q"}, headers=_proxied("198.51.100.1", "bad"))
    spoofed = client.post(ASK_URL, json={"question": "q"}, headers=_proxied("198.51.100.2", "bad"))

    assert first.status_code == 200
    assert spoofed.status_code == 429


def test_ask_refuses_direct_callers_when_the_proxy_is_required(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "ask_proxy_secret", SecretStr(PROXY_SECRET))
    monkeypatch.setattr(settings, "ask_require_proxy_secret", True)
    client = TestClient(create_app(api_deps=_harness().deps, auth_config=AUTH))

    direct = client.post(ASK_URL, json={"question": "q"})
    wrong = client.post(ASK_URL, json={"question": "q"}, headers=_proxied("198.51.100.1", "bad"))
    proxied = client.post(ASK_URL, json={"question": "q"}, headers=_proxied("198.51.100.1"))

    assert direct.status_code == 403
    assert direct.json()["code"] == "forbidden"
    assert wrong.status_code == 403
    assert proxied.status_code == 200


def test_ask_maps_upstream_failures_to_502() -> None:
    harness = _harness(ask_graph=_FailingGraph())
    client = TestClient(create_app(api_deps=harness.deps, auth_config=AUTH))

    response = client.post(ASK_URL, json={"question": "PAYE?"})

    assert response.status_code == 502
    assert response.json()["code"] == "upstream_error"


def test_ask_continues_an_existing_conversation() -> None:
    store = InMemoryConversationStore()
    conversation_id = asyncio.run(store.create(fingerprint="testclient"))
    asyncio.run(
        store.append(
            conversation_id,
            [Turn(role="user", content="prior turn")],
            owner="testclient",
        )
    )
    graph = _FakeAnswerGraph()
    harness = _harness(ask_store=store, ask_graph=graph)
    client = TestClient(create_app(api_deps=harness.deps, auth_config=AUTH))

    response = client.post(
        ASK_URL,
        json={"question": "follow-up", "conversation_id": conversation_id},
    )

    assert response.status_code == 200
    assert response.json()["conversation_id"] == conversation_id
    assert [turn.content for turn in graph.calls[0]["history"]] == ["prior turn"]


def test_ask_timeout_maps_to_504() -> None:
    harness = _harness(ask_graph=_SlowGraph())
    client = TestClient(create_app(api_deps=harness.deps, auth_config=AUTH))
    original = settings.ask_timeout_seconds
    settings.ask_timeout_seconds = 0.001
    try:
        response = client.post(ASK_URL, json={"question": "PAYE?"})
    finally:
        settings.ask_timeout_seconds = original

    assert response.status_code == 504
    assert response.json()["code"] == "gateway_timeout"


def test_ask_wraps_provider_failures_as_502() -> None:
    harness = _harness(ask_graph=_ExplodingGraph())
    client = TestClient(create_app(api_deps=harness.deps, auth_config=AUTH))

    response = client.post(ASK_URL, json={"question": "PAYE?"})

    assert response.status_code == 502
    assert response.json()["code"] == "upstream_error"


def test_unexpected_store_failure_returns_the_error_envelope() -> None:
    harness = _harness(ask_store=_BrokenStore())
    client = TestClient(
        create_app(api_deps=harness.deps, auth_config=AUTH),
        raise_server_exceptions=False,
    )

    response = client.post(ASK_URL, json={"question": "PAYE?"})

    assert response.status_code == 500
    body = response.json()
    assert body["code"] == "internal_error"
    assert "api_root" in body["links"]


def test_ask_rejects_oversized_bodies(client: TestClient) -> None:
    response = client.post(ASK_URL, json={"question": "x" * 20_000})

    assert response.status_code == 413
    assert response.json()["code"] == "request_too_large"


def test_ask_unknown_conversation_is_not_found(client: TestClient) -> None:
    response = client.post(
        ASK_URL,
        json={"question": "PAYE?", "conversation_id": str(uuid4())},
    )

    assert response.status_code == 404
    assert response.json()["code"] == "not_found"


def test_ask_rejects_a_malformed_conversation_id(client: TestClient) -> None:
    response = client.post(
        ASK_URL,
        json={"question": "PAYE?", "conversation_id": "not-a-uuid"},
    )

    assert response.status_code == 422


def test_ask_cannot_read_another_owners_conversation() -> None:
    store = InMemoryConversationStore()
    conversation_id = asyncio.run(store.create(fingerprint="someone-else"))
    harness = _harness(ask_store=store)
    client = TestClient(create_app(api_deps=harness.deps, auth_config=AUTH))

    response = client.post(
        ASK_URL,
        json={"question": "PAYE?", "conversation_id": conversation_id},
    )

    assert response.status_code == 404
    assert response.json()["code"] == "not_found"


def test_search_returns_hypermedia_without_embeddings(
    client: TestClient, harness: _Harness
) -> None:
    token = _login(client)

    response = client.post(
        "/api/v1/search",
        json={"query": "how is PAYE withheld", "top_k": 2},
        headers=_auth(token),
    )

    assert response.status_code == 200
    body = response.json()
    assert body["query_type"] in {"factual", "calculation", "procedural"}
    assert body["results"]
    assert "embedding" not in body["results"][0]
    assert body["results"][0]["links"]["source"]["href"] == "https://www.ird.gov.lk/paye"
    assert set(body["links"]) == {"self", "stats", "cache_stats", "api_root"}

    event = harness.analytics.events[0]
    assert event["source"] is SearchSource.api
    assert event["search_mode"] is SearchMode.hybrid


def test_invalid_search_payload_returns_the_envelope(client: TestClient) -> None:
    token = _login(client)

    response = client.post(
        "/api/v1/search", json={"query": "x", "top_k": 999}, headers=_auth(token)
    )

    assert response.status_code == 422
    body = response.json()
    assert body["code"] == "validation_error"
    assert body["errors"]
    assert body["links"]["api_root"]["href"].endswith("/api/v1")


def test_service_errors_map_to_statuses() -> None:
    harness = _harness(retriever_error=NotFoundError("no documents match"))
    client = TestClient(create_app(api_deps=harness.deps, auth_config=AUTH))
    token = _login(client)

    response = client.post("/api/v1/search", json={"query": "paye"}, headers=_auth(token))

    assert response.status_code == 404
    assert response.json()["code"] == "not_found"


def test_unknown_route_uses_the_envelope(client: TestClient) -> None:
    response = client.get("/nope")

    assert response.status_code == 404
    assert response.json()["code"] == "not_found"
    assert "api_root" in response.json()["links"]


def test_auth_config_reports_every_missing_value(monkeypatch) -> None:
    for name in ("API_AUTH_PASSWORD_HASH", "API_AUTH_SECRET", "API_KEY_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    settings = Settings(_env_file=None, api_auth_username=USERNAME)

    with pytest.raises(RuntimeError, match="API_AUTH_PASSWORD_HASH"):
        AuthConfig.from_settings(settings)


def test_auth_config_rejects_a_short_secret() -> None:
    settings = Settings(
        _env_file=None,
        api_auth_username=USERNAME,
        api_auth_password_hash=SecretStr(AUTH.password_hash),
        api_auth_secret=SecretStr("too-short"),
    )

    with pytest.raises(RuntimeError, match="at least 32 bytes"):
        AuthConfig.from_settings(settings)


def test_cache_stats_advertise_their_actions(client: TestClient) -> None:
    token = _login(client)

    body = client.get("/api/v1/cache", headers=_auth(token)).json()

    assert body["total_entries"] == 7
    assert body["links"]["cache_clear"]["method"] == "DELETE"
    assert body["links"]["cache_expire"]["method"] == "POST"


def test_cache_mutations_report_counts(client: TestClient) -> None:
    token = _login(client)

    cleared = client.delete("/api/v1/cache", headers=_auth(token))
    expired = client.post("/api/v1/cache/expire", headers=_auth(token))

    assert cleared.status_code == 200
    assert cleared.json()["deleted"] == 7
    assert expired.json()["deleted"] == 2
    assert "cache_stats" in cleared.json()["links"]


def test_enqueue_job_returns_location(client: TestClient) -> None:
    token = _login(client)

    response = client.post(
        JOBS_URL,
        json={"type": "pipeline.refresh", "params": {"full": True}},
        headers=_auth(token),
    )

    assert response.status_code == 202
    assert response.headers["location"].endswith(f"{JOBS_URL}/run-1")
    assert response.json()["run_id"] == "run-1"
    assert response.json()["reused"] is False


def test_list_jobs_returns_an_empty_page(client: TestClient) -> None:
    token = _login(client)

    response = client.get(JOBS_URL, headers=_auth(token))

    assert response.status_code == 200
    assert response.json()["items"] == []
    assert response.json()["links"]["self"]["href"].endswith(JOBS_URL)


def test_job_detail_maps_not_found(client: TestClient) -> None:
    token = _login(client)

    response = client.get(f"{JOBS_URL}/missing", headers=_auth(token))

    assert response.status_code == 404
    assert response.json()["code"] == "not_found"


def test_job_detail_links_to_the_tenant_run(client: TestClient, monkeypatch) -> None:
    monkeypatch.setattr(settings, "hatchet_dashboard_url", "http://localhost:8888")
    monkeypatch.setattr(settings, "hatchet_dashboard_tenant", "tenant-1")
    token = _login(client)

    body = client.get(f"{JOBS_URL}/run-1", headers=_auth(token)).json()

    assert body["links"]["dashboard"]["href"] == (
        "http://localhost:8888/tenants/tenant-1/runs/run-1"
    )


def test_job_detail_omits_the_dashboard_without_a_tenant(client: TestClient, monkeypatch) -> None:
    monkeypatch.setattr(settings, "hatchet_dashboard_url", "http://localhost:8888")
    monkeypatch.setattr(settings, "hatchet_dashboard_tenant", None)
    token = _login(client)

    body = client.get(f"{JOBS_URL}/run-1", headers=_auth(token)).json()

    assert "dashboard" not in body["links"]


def test_job_cancel_and_replay_return_actions(client: TestClient) -> None:
    token = _login(client)

    cancelled = client.post(f"{JOBS_URL}/run-1/cancel", headers=_auth(token))
    replayed = client.post(f"{JOBS_URL}/run-1/replay", headers=_auth(token))

    assert cancelled.status_code == 202
    assert cancelled.json()["action"] == "cancel"
    assert replayed.status_code == 202
    assert replayed.json()["action"] == "replay"


def test_scrape_and_pipeline_endpoints_enqueue_jobs(client: TestClient) -> None:
    token = _login(client)

    scraped = client.post(
        SCRAPE_URL,
        json={"full": True, "idempotency_key": "scrape-1"},
        headers=_auth(token),
    )
    refreshed = client.post(
        PIPELINE_REFRESH_URL,
        json={"target": "pending", "max_tokens": 1000},
        headers=_auth(token),
    )

    assert scraped.status_code == 202
    assert scraped.headers["location"].endswith(f"{JOBS_URL}/run-1")
    assert refreshed.status_code == 202


def test_ingest_endpoints_enqueue_pending_or_document(client: TestClient) -> None:
    token = _login(client)
    document_id = uuid4()

    pending = client.post(INGEST_URL, json={}, headers=_auth(token))
    document = client.post(
        INGEST_URL,
        json={"document_id": str(document_id)},
        headers=_auth(token),
    )

    assert pending.status_code == 202
    assert document.status_code == 202


def test_scrape_and_ingest_status_endpoints(client: TestClient) -> None:
    token = _login(client)

    scrape = client.get(f"{SCRAPE_URL}/status", headers=_auth(token))
    ingest = client.get(f"{INGEST_URL}/status", headers=_auth(token))
    urls = client.get(f"{SCRAPE_URL}/urls", headers=_auth(token))

    assert scrape.status_code == 200
    assert scrape.json()["total"] == 2
    assert ingest.status_code == 200
    assert ingest.json()["total_documents"] == 3
    assert urls.status_code == 200
    assert urls.json()["items"] == []


ASK_STREAM_URL = "/api/v1/ask/stream"


class _ReportingAnswerGraph(_FakeAnswerGraph):
    """Reports two stages, as the real nodes do, then answers."""

    async def ainvoke(self, state: Any) -> Any:
        report("retrieve", "active", "Searching IRD documents")
        report("retrieve", "done", "Found 1 passage in 1 document", passages=1, documents=1)
        return await super().ainvoke(state)


class _StallingGraph:
    """Reports a stage, then outlives the ask timeout."""

    async def ainvoke(self, state: Any) -> Any:
        report("retrieve", "active", "Searching IRD documents")
        await asyncio.sleep(0.2)
        return dict(state)


def _sse_events(text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for frame in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in frame.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def test_ask_stream_sends_stages_then_the_same_answer_as_ask() -> None:
    harness = _harness(ask_graph=_ReportingAnswerGraph())
    client = TestClient(create_app(api_deps=harness.deps, auth_config=AUTH))

    streamed = client.post(ASK_STREAM_URL, json={"question": "How is PAYE withheld?"})
    plain = client.post(ASK_URL, json={"question": "How is PAYE withheld?"})

    assert streamed.status_code == 200
    assert streamed.headers["content-type"].startswith("text/event-stream")
    assert streamed.headers["cache-control"] == "no-cache, no-transform"
    events = _sse_events(streamed.text)
    assert [name for name, _ in events] == ["stage", "stage", "answer"]
    assert events[0][1] == {
        "stage": "retrieve",
        "status": "active",
        "label": "Searching IRD documents",
        "detail": {},
    }
    assert events[1][1]["detail"] == {"passages": 1, "documents": 1}
    answer = events[2][1]
    expected = plain.json()
    assert set(answer) == set(expected)
    for key in ("answer", "refused", "reason", "citations", "follow_up_questions", "usage"):
        assert answer[key] == expected[key]


def test_ask_stream_rate_limit_is_a_plain_json_429() -> None:
    harness = _harness(
        ask_graph=_ReportingAnswerGraph(), ask_limiter=QuotaLimiter([RateLimitRule(1, 60)])
    )
    client = TestClient(create_app(api_deps=harness.deps, auth_config=AUTH))

    first = client.post(ASK_STREAM_URL, json={"question": "first"})
    second = client.post(ASK_STREAM_URL, json={"question": "second"})

    assert first.status_code == 200
    assert second.status_code == 429
    assert second.headers["content-type"].startswith("application/json")
    assert second.json()["code"] == "rate_limited"
    assert int(second.headers["retry-after"]) >= 1


def test_ask_stream_rejects_a_blank_question_as_json(client: TestClient) -> None:
    response = client.post(ASK_STREAM_URL, json={"question": "   "})

    assert response.status_code == 422
    assert response.json()["code"] == "validation_error"


def test_ask_stream_failure_before_any_stage_is_a_json_error() -> None:
    harness = _harness(ask_graph=_FailingGraph())
    client = TestClient(create_app(api_deps=harness.deps, auth_config=AUTH))

    response = client.post(ASK_STREAM_URL, json={"question": "PAYE?"})

    assert response.status_code == 502
    assert response.json()["code"] == "upstream_error"


def test_ask_stream_timeout_after_a_stage_is_an_error_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "ask_timeout_seconds", 0.05)
    harness = _harness(ask_graph=_StallingGraph())
    client = TestClient(create_app(api_deps=harness.deps, auth_config=AUTH))

    response = client.post(ASK_STREAM_URL, json={"question": "PAYE?"})

    assert response.status_code == 200
    events = _sse_events(response.text)
    assert [name for name, _ in events] == ["stage", "error"]
    assert events[1][1] == {
        "status": 504,
        "code": "gateway_timeout",
        "detail": "The answer took too long to generate",
    }


def test_ask_stream_body_is_size_limited(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "ask_max_body_bytes", 10)
    client = TestClient(create_app(api_deps=_harness().deps, auth_config=AUTH))

    response = client.post(ASK_STREAM_URL, json={"question": "How is PAYE withheld?"})

    assert response.status_code == 413
