"""Rendering helpers for API responses (Rich tables and console lines)."""

from __future__ import annotations

from typing import Any

from rich.console import Console
from rich.table import Table


def format_sources(results: list[dict[str, Any]]) -> list[str]:
    """One numbered ``[n] title — url`` line per result."""
    lines: list[str] = []
    for i, item in enumerate(results, 1):
        metadata = item.get("metadata") or {}
        title = metadata.get("document_title") or metadata.get("title") or "Untitled"
        url = metadata.get("from_url") or metadata.get("url") or "no URL"
        lines.append(f"  [{i}] {title} — {url}")
    return lines


def print_sources(results: list[dict[str, Any]], console: Console) -> None:
    if not results:
        return
    console.print("\n[bold]Sources[/bold]")
    for line in format_sources(results):
        # soft_wrap keeps long URLs on one line so they stay copy-pasteable.
        console.print(line, markup=False, highlight=False, soft_wrap=True)


def print_status_table(title: str, rows: list[tuple[str, str]]) -> None:
    console = Console()
    table = Table(title=title, show_lines=False, padding=(0, 2))
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")
    for key, value in rows:
        table.add_row(key, value)
    console.print(table)


def print_search_results(body: dict[str, Any]) -> None:
    console = Console()
    results = body.get("results") or []
    if not results:
        console.print("[yellow]No results found.[/yellow]")
        return

    table = Table(title="Search Results", show_lines=True, padding=(0, 1))
    table.add_column("#", style="dim", justify="right", width=3)
    table.add_column("Title", style="bold")
    table.add_column("Score", justify="right")
    table.add_column("Snippet", style="cyan", overflow="fold")
    for i, item in enumerate(results, 1):
        metadata = item.get("metadata") or {}
        title = str(metadata.get("document_title") or "Untitled")
        snippet = str(item.get("content") or "")
        table.add_row(str(i), title, _score_label(item), snippet)
    console.print(table)

    timings = body.get("timings") or {}
    parts = [f"cache={'hit' if body.get('cache_hit') else 'miss'}"]
    if body.get("multi_query"):
        parts.append("multi-query")
    if timings.get("total_ms") is not None:
        parts.append(f"total {timings.get('total_ms')}ms")
    console.print("\n[dim]" + " · ".join(parts) + "[/dim]")

    if body.get("context"):
        console.print("\n[bold]Assembled Context:[/bold]")
        console.print(str(body["context"]))


def _score_label(item: dict[str, Any]) -> str:
    vector = item.get("vector_score")
    keyword = item.get("keyword_score")
    if vector is not None and keyword is not None:
        return f"[cyan]{vector:.3f}[/cyan] / [magenta]{keyword:.3f}[/magenta]"
    return f"[cyan]{float(item.get('score', 0.0)):.3f}[/cyan]"


def print_ask(body: dict[str, Any]) -> None:
    console = Console()
    if body.get("refused"):
        reason = body.get("reason") or "refused"
        console.print(f"[bold red]Refused[/bold red] — {reason}")
    else:
        console.print(str(body.get("answer", "")))

    citations = body.get("citations") or []
    if citations:
        console.print("\n[bold]Citations[/bold]")
        for i, cite in enumerate(citations, 1):
            title = cite.get("title") or "Untitled"
            url = cite.get("url") or ""
            console.print(f"  [{i}] {title}{_pages(cite)} — {url}")
            snippet = cite.get("snippet")
            if snippet:
                console.print(f"      {snippet}", markup=False, soft_wrap=True)


def _pages(cite: dict[str, Any]) -> str:
    start = cite.get("page_start")
    end = cite.get("page_end")
    if start is not None and end is not None:
        return f" (p. {start}-{end})"
    if start is not None:
        return f" (p. {start})"
    return ""


def print_job_details(body: dict[str, Any]) -> None:
    console = Console()
    status = str(body.get("status", "unknown"))
    color = {
        "succeeded": "green",
        "succeeded_with_errors": "yellow",
        "failed": "red",
        "cancelled": "dim",
    }.get(status, "white")
    console.print(f"[bold]Job {body.get('id')}[/bold] — [{color}]{status}[/{color}]")
    if body.get("error"):
        console.print(f"[red]{body['error']}[/red]")

    output = body.get("output")
    if output:
        console.print("Output:")
        console.print(str(output))

    tasks = body.get("tasks") or []
    if tasks:
        table = Table(title="Tasks", show_lines=False, padding=(0, 2))
        table.add_column("Name", style="bold")
        table.add_column("Status")
        table.add_column("Duration", justify="right")
        for task in tasks:
            table.add_row(
                str(task.get("name")),
                str(task.get("status")),
                _ms(task.get("duration_ms")),
            )
        console.print(table)

    if body.get("duration_ms") is not None:
        console.print(f"[dim]Total {_ms(body.get('duration_ms'))}[/dim]")


def _ms(value: Any) -> str:
    if value is None:
        return "—"
    return f"{int(value)}ms"


def print_registry(body: dict[str, Any]) -> None:
    console = Console()
    items = body.get("items") or []
    table = Table(title="URL Registry")
    table.add_column("URL", style="cyan")
    table.add_column("Category", style="green")
    table.add_column("Label", style="yellow")
    table.add_column("Type", style="magenta")
    for entry in items:
        table.add_row(
            str(entry.get("url")),
            str(entry.get("category")),
            str(entry.get("label")),
            str(entry.get("kind")),
        )
    console.print(table)


def print_scrape_status(body: dict[str, Any]) -> None:
    total = body.get("total", 0)
    if total == 0:
        Console().print("[dim]No documents scraped yet.[/dim]")
        return
    print_status_table(
        "Scrape Status",
        [
            ("Total documents", str(total)),
            ("Scraped (last 24h)", str(body.get("recent"))),
            ("First scrape", str(body.get("first_scrape"))),
            ("Last scrape", str(body.get("last_scrape"))),
        ],
    )


def print_ingest_status(body: dict[str, Any]) -> None:
    if body.get("total_documents", 0) == 0:
        Console().print("[dim]No documents in database.[/dim]")
        return
    print_status_table(
        "Ingestion Status",
        [
            ("Total documents", str(body.get("total_documents"))),
            ("Ingested", str(body.get("ingested"))),
            ("Pending", str(body.get("pending"))),
        ],
    )


def print_cache_stats(body: dict[str, Any]) -> None:
    if body.get("total_entries", 0) == 0:
        Console().print("[yellow]Cache is empty.[/yellow]")
        return
    print_status_table(
        "Cache Statistics",
        [
            ("Cached queries", str(body.get("total_entries"))),
            ("Total hits", str(body.get("total_hits"))),
            ("Hit rate", f"{float(body.get('hit_rate', 0.0)):.1%}"),
            ("Oldest entry", f"{float(body.get('oldest_entry_hours', 0.0)):.1f}h ago"),
        ],
    )


def print_stats(body: dict[str, Any]) -> None:
    if body.get("total_queries", 0) == 0:
        Console().print("[yellow]No search logs yet.[/yellow]")
        return
    print_status_table(
        "Search Analytics",
        [
            ("Total queries", str(body.get("total_queries"))),
            ("Avg latency", f"{float(body.get('avg_latency_ms', 0.0)):.0f}ms"),
            ("Hit rate", f"{float(body.get('hit_rate', 0.0)):.1%}"),
            ("Avg top score", f"{float(body.get('avg_top_score', 0.0)):.3f}"),
            ("Cache hits", str(body.get("cache_hit_count"))),
            ("Multi-query", str(body.get("multi_query_count"))),
        ],
    )
    failed = body.get("no_result_queries") or []
    if failed:
        console = Console()
        console.print("\n[bold]Top Failed Queries[/bold]")
        for query in failed:
            console.print(f"  - {query}")
