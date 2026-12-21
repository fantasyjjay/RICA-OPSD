"""CPU regressions for untied output-head loading and early invalid generation."""
import ast
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


loader = load_file('fallback_loader', REPO / 'verl/utils/vllm_transformers_loader.py')
health = load_file('rollout_health', REPO / 'verl/utils/webshop_rollout_health.py')


def copy_weight(param, weight):
    param.values = list(weight)


def model(tied=False, rank=None):
    def slice_weight(param, weight):
        param.values = list(weight[rank * 2:(rank + 1) * 2])
    embedding = SimpleNamespace(values=[0, 0], weight_loader=slice_weight if rank is not None else copy_weight)
    head = embedding if tied else SimpleNamespace(values=[0, 0], weight_loader=slice_weight if rank is not None else copy_weight)
    params = {'model.embed_tokens.weight': embedding}
    if not tied:
        params['lm_head.weight'] = head
    return SimpleNamespace(model=SimpleNamespace(base_model_prefix='model'),
                           config=SimpleNamespace(tie_word_embeddings=tied),
                           named_parameters=lambda: list(params.items())), params, head


def fixed_load(obj, weights):
    return loader.load_transformers_fallback_weights(
        obj, weights, default_weight_loader=copy_weight,
        is_pp_missing_parameter=lambda name, model: False,
    )


def test_actual_old_loader_skips_head_and_fix_loads_it():
    source = Path(os.environ.get('VLLM_082_SOURCE', ''))
    if not source.is_file():
        pytest.skip('Old vLLM source is unavailable')
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'TransformersModel')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'load_weights')
    method.returns = None
    for arg in method.args.args:
        arg.annotation = None
    namespace = {'maybe_prefix': lambda p, n: f'{p}.{n}',
                 'is_pp_missing_parameter': lambda name, obj: False,
                 'default_weight_loader': copy_weight}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), 'exec'), namespace)
    obj, params, head = model()
    weights = [('model.embed_tokens.weight', [2, 3]), ('lm_head.weight', [7, 11])]
    old_loaded = namespace['load_weights'](obj, weights)
    assert old_loaded == {'model.embed_tokens.weight'}
    assert head.values == [0, 0]
    loaded = fixed_load(obj, iter(weights))
    assert loaded == set(params)
    assert head.values == [7, 11]


@pytest.mark.parametrize('rank', [0, 1])
def test_tensor_parallel_loader_is_preserved(rank):
    obj, params, head = model(rank=rank)
    fixed_load(obj, [('model.embed_tokens.weight', [1, 2, 3, 4]), ('lm_head.weight', [5, 6, 7, 8])])
    assert head.values == ([5, 6] if rank == 0 else [7, 8])


def test_missing_output_head_stops_sync():
    obj, _, _ = model()
    with pytest.raises(RuntimeError, match='lm_head.weight'):
        fixed_load(obj, [('model.embed_tokens.weight', [1, 2])])


def test_tied_head_still_uses_embedding():
    obj, params, head = model(tied=True)
    loaded = fixed_load(obj, [('model.embed_tokens.weight', [3, 4]), ('lm_head.weight', [3, 4])])
    assert loaded == set(params)
    assert head.values == [3, 4]


def test_wrapped_fallback_detection():
    Fallback = type('TransformersModel', (), {'__module__': 'vllm.model_executor.models.transformers'})
    fallback = Fallback()
    assert loader.transformers_fallback_model(SimpleNamespace(runnable=fallback)) is fallback
    assert loader.transformers_fallback_model(SimpleNamespace()) is None


def test_native_dispatch_uses_original_loader():
    tree = ast.parse((REPO / 'verl/workers/sharding_manager/fsdp_vllm.py').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'FSDPVLLMShardingManager')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'update_params')
    class NativeModel:
        def load_weights(self, weights):
            self.received = dict(weights)
            return set(self.received)
    native = NativeModel()
    namespace = {
        'transformers_fallback_model': loader.transformers_fallback_model,
        'load_transformers_fallback_weights': lambda *a: pytest.fail('Native model went through fallback'),
        'patch_vllm_moe_model_weight_loader': lambda m: None,
        'get_torch_device': lambda: SimpleNamespace(current_device=lambda: 0),
        'DTensor': type('DTensor', (), {}), 'logger': SimpleNamespace(info=lambda *a: None),
    }
    exec(compile(ast.Module(body=[method], type_ignores=[]), 'update_params', 'exec'), namespace)
    obj = SimpleNamespace(model_runner=SimpleNamespace(model=native), base_sync_done=False)
    namespace['update_params'](obj, {'lm_head.weight': [1, 2]})
    assert native.received == {'lm_head.weight': [1, 2]}
    assert obj.base_sync_done is True


def test_generation_check_accepts_formatted_rollout():
    result = health.check_webshop_rollout_health([1, 1, 1, 0], [80, 90, 512, 100], 512)
    assert result == {'valid_action_ratio': 0.75, 'response_clip_ratio': 0.25}


@pytest.mark.parametrize('valids,lengths', [([0, 0], [512, 512]), ([1, 1], [512, 512])])
def test_generation_check_stops_garbage_before_update(valids, lengths):
    with pytest.raises(RuntimeError, match='before actor update'):
        health.check_webshop_rollout_health(valids, lengths, 512)
