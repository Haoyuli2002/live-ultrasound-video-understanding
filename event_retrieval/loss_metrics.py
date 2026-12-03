"""Detached, token-weighted NTP diagnostics (body includes supervised EOS)."""

GROUPS = ("wait_action", "answer_action", "answer_body", "wait_body")


def summarize_ce(sums, split):
    """Consume global CE sums/counts; absent groups remain null, never zero CE."""
    result = {}
    for name, (total, count) in zip(GROUPS, sums.tolist(), strict=True):
        result[f"{split}_{name}_ce"] = total / count if count else None
        result[f"{split}_{name}_tokens"] = int(count)
    result[f"{split}_supervised_tokens"] = int(sums[:, 1].sum().item())
    return result
