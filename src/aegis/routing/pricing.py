"""Token prices and cost accounting (USD).

Built-in prices cover first-party Anthropic models (per-MTok list prices, Nov 2026 - verify against
https://www.anthropic.com/pricing and override in the config's ``pricing`` section). Other providers' prices
change often and differ by contract, so they come from the config; unpriced traffic is costed at 0 and
counted in ``aegis_unpriced_requests_total``.
"""

from __future__ import annotations

from aegis.config import DeploymentConfig, PriceConfig
from aegis.core.types import Usage


def _p(inp: float, out: float, cache_read: float | None = None, **extra: float | int) -> PriceConfig:
    return PriceConfig(input=inp, output=out, cache_read=cache_read, **extra)


BUILTIN_PRICES: dict[str, PriceConfig] = {
    "claude-fable-5-2": _p(8.0, 40.0, 0.20),
    "claude-mythos-5-2": _p(8.0, 40.0, 0.20),
    "claude-fable-5-1": _p(10.0, 50.0, 0.25),
    "claude-mythos-5-1": _p(10.0, 50.0, 0.25),
    "claude-fable-5": _p(10.0, 50.0),
    "claude-opus-5-5": _p(4.0, 20.0, 0.20),
    "claude-opus-5": _p(5.0, 25.0),
    "claude-opus-4-8": _p(5.0, 25.0),
    "claude-opus-4-7": _p(5.0, 25.0),
    "claude-opus-4-6": _p(5.0, 25.0),
    "claude-sonnet-5-5": _p(2.0, 10.0, 0.10),
    "claude-sonnet-5": _p(2.0, 10.0),
    "claude-sonnet-4-6": _p(3.0, 15.0),
    "claude-haiku-5-5": _p(0.10, 0.50, long_context_threshold=100_000, long_input=0.50, long_output=2.50),
    "claude-haiku-4-5": _p(1.0, 5.0),
}


class PriceBook:
    def __init__(self, configured: dict[str, PriceConfig] | None = None) -> None:
        self.configured = configured or {}

    def lookup(self, deployment: DeploymentConfig, served_model: str | None = None) -> PriceConfig | None:
        candidates = [deployment.price, served_model, deployment.key, deployment.model]
        for table in (self.configured, BUILTIN_PRICES):
            for name in candidates:
                if name and name in table:
                    return table[name]
        return None

    @staticmethod
    def cost(price: PriceConfig | None, usage: Usage) -> float:
        if price is None:
            return 0.0
        inp, out = price.input, price.output
        if price.long_context_threshold and usage.prompt_tokens > price.long_context_threshold:
            inp = price.long_input if price.long_input is not None else inp
            out = price.long_output if price.long_output is not None else out
        cache_read = price.cache_read if price.cache_read is not None else 0.1 * price.input
        cache_write = price.cache_write if price.cache_write is not None else 1.25 * price.input
        cache_write_1h = price.cache_write_1h if price.cache_write_1h is not None else 2.0 * price.input
        total = (
            usage.input_tokens * inp
            + usage.output_tokens * out
            + usage.cache_read_tokens * cache_read
            + usage.cache_write_tokens * cache_write
            + usage.cache_write_1h_tokens * cache_write_1h
        )
        return total / 1_000_000

    def estimate(self, deployment: DeploymentConfig, prompt_tokens: int, output_tokens: int) -> float:
        return self.cost(
            self.lookup(deployment), Usage(input_tokens=prompt_tokens, output_tokens=output_tokens)
        )
