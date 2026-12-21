"""Load full actor weights into vLLM's Transformers fallback without losing lm_head."""


def transformers_fallback_model(model):
    """Return the fallback model, including an optional graph wrapper."""
    for candidate in (model, getattr(model, "runnable", None)):
        if candidate is not None and any(
            cls.__module__ == "vllm.model_executor.models.transformers"
            for cls in type(candidate).__mro__
        ):
            return candidate
    return None


def load_transformers_fallback_weights(
    model, weights, *, default_weight_loader=None, is_pp_missing_parameter=None
):
    """Prefer exact parameter names, then the HF base prefix; require full coverage.

    vLLM 0.8.2 prefixes ``lm_head.weight`` before checking its parameter table,
    silently omitting untied output heads. Parameter-specific loaders still
    handle tensor parallel slicing, padding, and replicated parameters here.
    """
    if default_weight_loader is None:
        from vllm.model_executor.model_loader.weight_utils import default_weight_loader
    if is_pp_missing_parameter is None:
        from vllm.model_executor.models.utils import is_pp_missing_parameter

    params = dict(model.named_parameters())
    prefix = model.model.base_model_prefix
    loaded = set()
    for source_name, weight in weights:
        name = source_name
        if name not in params and prefix and not name.startswith(prefix + "."):
            name = prefix + "." + name
        if is_pp_missing_parameter(name, model):
            continue
        if name not in params:
            # State dicts may also contain non-parameter buffers. Full parameter
            # coverage below catches a wrong name instead of silent omission.
            continue
        param = params[name]
        loader = getattr(param, "weight_loader", default_weight_loader)
        loader(param, weight)
        loaded.add(name)

    missing = set(params) - loaded
    if missing:
        raise RuntimeError(
            "Incomplete vLLM Transformers weight sync; missing parameters: "
            + ", ".join(sorted(missing)[:12])
        )
    return loaded
