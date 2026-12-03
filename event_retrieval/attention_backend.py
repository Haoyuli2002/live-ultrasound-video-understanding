"""Inspect the kernels actually bound to Qwen's linear-attention layers."""
from importlib.metadata import PackageNotFoundError, version


def inspect_attention_backend(backbone, *, require_fla=False):
    layers = []
    for name, module in backbone.model.model.language_model.named_modules():
        kernel = getattr(module, 'chunk_gated_delta_rule', None)
        if kernel is not None:
            origin = getattr(kernel, '__module__', '')
            layers.append(dict(name=name, chunk_kernel=origin + '.' + getattr(kernel, '__name__', type(kernel).__name__),
                               fla=origin.startswith('fla.'),
                               causal_conv1d=getattr(module, 'causal_conv1d_fn', None) is not None))
    active = bool(layers) and all(layer['fla'] for layer in layers)
    if require_fla and not active:
        raise RuntimeError('This run requires FLA in every Qwen linear-attention layer; check the frozen fastdeps/PYTHONPATH before allocating training tensors.')
    versions = {}
    for package in ('torch', 'transformers', 'fla-core', 'flash-linear-attention', 'causal-conv1d'):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return dict(all_linear_layers_use_fla=active, linear_layers=len(layers), layers=layers, versions=versions,
                note='FLA delta-rule and causal convolution are independent backends; convolution may remain native PyTorch.')
