"""Checks for the all-invalid, length-capped WebShop generation failure."""

import math


def check_webshop_rollout_health(
    action_valids, response_lengths, max_response_length,
    minimum_valid_ratio=0.5, maximum_clip_ratio=0.8,
):
    valids = [float(value) for value in action_valids]
    lengths = [int(value) for value in response_lengths]
    if not valids or len(valids) != len(lengths):
        raise RuntimeError("WebShop rollout health check requires aligned, nonempty actions")
    if any(not math.isfinite(value) or value not in (0.0, 1.0) for value in valids):
        raise RuntimeError("WebShop rollout has invalid action metadata")
    valid_ratio = sum(valids) / len(valids)
    clip_ratio = sum(length >= max_response_length for length in lengths) / len(lengths)
    if valid_ratio < minimum_valid_ratio or clip_ratio > maximum_clip_ratio:
        raise RuntimeError(
            f"WebShop generation check failed before actor update: valid_action_ratio={valid_ratio:.4f}, "
            f"response_clip_ratio={clip_ratio:.4f}. Inspect initial generation and vLLM weight sync."
        )
    return {"valid_action_ratio": valid_ratio, "response_clip_ratio": clip_ratio}
