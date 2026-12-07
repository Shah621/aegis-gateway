"""``aegis`` command-line interface."""

import asyncio
import os
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from aegis import __version__

app = typer.Typer(help="aegis-gateway: an enterprise LLM API gateway.", no_args_is_help=True)
console = Console()


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="Bind address.")] = "0.0.0.0",
    port: Annotated[int, typer.Option(help="Port.")] = 8080,
    workers: Annotated[int, typer.Option(help="Worker processes (use Redis when > 1).")] = 1,
    config: Annotated[
        Path | None, typer.Option(help="Gateway config YAML (default: AEGIS_CONFIG_PATH).")
    ] = None,
    log_level: Annotated[str, typer.Option(help="debug | info | warning")] = "info",
) -> None:
    """Run the gateway."""
    import uvicorn

    from aegis.settings import get_settings
    from aegis.storage.db import migrate as run_migrations

    if config is not None:
        os.environ["AEGIS_CONFIG_PATH"] = str(config)
    os.environ.setdefault("AEGIS_LOG_LEVEL", log_level.upper())
    settings = get_settings()
    if settings.migrate_on_startup and ":memory:" not in settings.database_url:
        asyncio.run(run_migrations(settings.database_url))  # once, before workers fork
        os.environ["AEGIS_MIGRATE_ON_STARTUP"] = "false"
    uvicorn.run(
        "aegis.app:create_app",
        factory=True,
        host=host,
        port=port,
        workers=workers,
        log_level=log_level,
        access_log=False,
        proxy_headers=True,
        timeout_graceful_shutdown=30,
    )


@app.command("check-config")
def check_config(
    path: Annotated[Path, typer.Argument(help="Gateway config YAML.")] = Path("configs/gateway.yaml"),
) -> None:
    """Validate a gateway config and print its routes."""
    from aegis.config import load_config

    try:
        cfg = load_config(path)
    except Exception as exc:
        console.print(f"[red]invalid config:[/red] {exc}")
        raise typer.Exit(1) from exc
    table = Table(title=str(path))
    for column in ("model", "mode", "strategy", "deployments", "fallbacks", "retries", "hedge"):
        table.add_column(column)
    for g in cfg.models:
        table.add_row(
            ", ".join([g.name, *g.aliases]),
            g.mode,
            g.strategy,
            "\n".join(d.key for d in g.deployments),
            ", ".join(g.fallbacks) or "-",
            str(g.retries),
            f"{g.hedge_after_ms:.0f} ms" if g.hedge_after_ms else "-",
        )
    console.print(table)
    console.print(f"[green]valid[/green]: {len(cfg.providers)} providers, {len(cfg.models)} model groups")


@app.command()
def migrate() -> None:
    """Apply database migrations (AEGIS_DATABASE_URL)."""
    from aegis.settings import get_settings
    from aegis.storage.db import migrate as run

    asyncio.run(run(get_settings().database_url))
    console.print("[green]database is up to date[/green]")


@app.command("create-key")
def create_key(
    tenant: Annotated[str, typer.Option(help="Tenant name (created if missing).")],
    name: Annotated[str, typer.Option(help="Key name.")] = "default",
    models: Annotated[
        list[str] | None, typer.Option("--model", help="Allowed model (repeatable; default: all).")
    ] = None,
    rpm: Annotated[int | None, typer.Option(help="Requests per minute.")] = None,
    tpm: Annotated[int | None, typer.Option(help="Tokens per minute.")] = None,
    budget_usd: Annotated[float | None, typer.Option(help="Spend budget per period (USD).")] = None,
    period: Annotated[str, typer.Option(help="daily | monthly | total")] = "monthly",
) -> None:
    """Create an API key directly in the database and print it (shown once)."""
    from aegis.settings import get_settings
    from aegis.storage.db import create_engine, session_factory
    from aegis.storage.db import migrate as run_migrations
    from aegis.storage.keys import KeyStore

    async def go() -> str:
        settings = get_settings()
        await run_migrations(settings.database_url)
        engine = create_engine(settings.database_url)
        try:
            store = KeyStore(session_factory(engine), settings.key_pepper.get_secret_value())
            t = await store.tenant_by_name(tenant) or await store.create_tenant(tenant)
            raw, _ = await store.create_key(
                t.id,
                name,
                allowed_models=models or None,
                rpm=rpm,
                tpm=tpm,
                budget_usd=budget_usd,
                budget_period=period,
            )
            return raw
        finally:
            await engine.dispose()

    console.print(asyncio.run(go()), markup=False, highlight=False)


@app.command("mock-server")
def mock_server(
    host: Annotated[str, typer.Option()] = "0.0.0.0",
    port: Annotated[int, typer.Option()] = 9000,
    ttft_ms: Annotated[float, typer.Option(help="Delay before the first token.")] = 50.0,
    itl_ms: Annotated[float, typer.Option(help="Delay between streamed tokens.")] = 5.0,
    tokens: Annotated[int, typer.Option(help="Output tokens per response.")] = 32,
    error_rate: Annotated[float, typer.Option(help="Fraction of requests that fail.")] = 0.0,
    error_status: Annotated[int, typer.Option(help="HTTP status of injected failures.")] = 503,
    seed: Annotated[int | None, typer.Option()] = None,
) -> None:
    """Run the mock LLM server (OpenAI + Anthropic protocols) for demos and load tests."""
    import uvicorn

    from aegis.config import MockSettings
    from aegis.mock.server import create_mock_app

    settings = MockSettings(
        ttft_ms=ttft_ms,
        itl_ms=itl_ms,
        output_tokens=tokens,
        error_rate=error_rate,
        error_status=error_status,
        seed=seed,
    )
    uvicorn.run(create_mock_app(settings), host=host, port=port, log_level="warning", access_log=False)


@app.command()
def version() -> None:
    """Print the version."""
    console.print(f"aegis-gateway {__version__}")


if __name__ == "__main__":
    app()
