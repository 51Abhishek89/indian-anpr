"""Which variants to run, and which one val prefers."""


def variant_settings(config: dict, engine: str) -> dict[str, dict]:
    """Every variant for `engine`: the baseline with one thing changed."""
    changes = config["variants"] | config["engine_variants"][engine]
    return {name: config["baseline"] | change for name, change in changes.items()}


def best_setting(runs: list[dict]) -> dict:
    """Highest exact match, then lowest CER. Ties keep the earlier, simpler run."""
    best = max(runs, key=lambda r: (r["exact_match"]["value"], -r["cer"]["value"]))
    return {"variant": best["variant"], "correction": best["correction"]}
