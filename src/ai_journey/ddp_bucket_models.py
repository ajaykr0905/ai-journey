"""The three small models of the Day 84 bucket check, with and without torch.

Each model has an analytic parameter list in DDP's registration order, so
the simulator and the verifier run without torch, and a torch builder that
the real check compares with that list. ``gpt2`` is the GPT-2 decoder of the
earlier DDP lab (``training_models.build_training_model``) at the Day 84
size: its head shares the token embedding, so DDP sees that tensor once.
``mlp`` is a float32 stack whose first and third weights are exactly 1 MiB,
so a 1 MiB limit closes a bucket on equality. ``mixed`` alternates float32
and float64 layers, so DDP must keep two dtype keys apart.
"""

from __future__ import annotations

from .ddp_bucket_sim import DdpBucketError, ParameterSpec
from .gpt2_config import GPT2Config

MODEL_NAMES = ("mlp", "mixed", "gpt2")
MLP_WIDTHS = (256, 1024, 1024, 256, 16)
MIXED_WIDTHS = (256, 512, 512, 256, 64)
MIXED_DTYPES = ("float32", "float64", "float32", "float64")
FEATURE_INPUTS = 4
TOKEN_INPUTS = 2


def _linear_specs(
    prefix: str, widths: tuple[int, ...], dtypes: tuple[str, ...], stride: int
) -> tuple[ParameterSpec, ...]:
    specs = []
    for layer, (inputs, outputs) in enumerate(zip(widths, widths[1:])):
        name = f"{prefix}{layer * stride}"
        specs.append(ParameterSpec(f"{name}.weight", outputs * inputs, dtypes[layer]))
        specs.append(ParameterSpec(f"{name}.bias", outputs, dtypes[layer]))
    return tuple(specs)


def gpt2_parameter_specs(config: GPT2Config) -> tuple[ParameterSpec, ...]:
    """Registration order of ``GPT2LanguageModel``; the tied head is not repeated."""

    if not isinstance(config, GPT2Config):
        raise DdpBucketError("gpt2 parameters need a GPT2Config")
    width = config.embedding_dim
    specs = [
        ParameterSpec("wte.weight", config.vocab_size * width, "float32"),
        ParameterSpec("wpe.weight", config.context_length * width, "float32"),
    ]
    block = (
        ("ln_1.weight", width),
        ("ln_1.bias", width),
        ("attn.c_attn.weight", 3 * width * width),
        ("attn.c_attn.bias", 3 * width),
        ("attn.c_proj.weight", width * width),
        ("attn.c_proj.bias", width),
        ("ln_2.weight", width),
        ("ln_2.bias", width),
        ("mlp.c_fc.weight", 4 * width * width),
        ("mlp.c_fc.bias", 4 * width),
        ("mlp.c_proj.weight", 4 * width * width),
        ("mlp.c_proj.bias", width),
    )
    for layer in range(config.layer_count):
        specs.extend(
            ParameterSpec(f"h.{layer}.{name}", numel, "float32")
            for name, numel in block
        )
    specs.append(ParameterSpec("ln_f.weight", width, "float32"))
    specs.append(ParameterSpec("ln_f.bias", width, "float32"))
    return tuple(specs)


def parameter_specs(name: str, config: GPT2Config) -> tuple[ParameterSpec, ...]:
    """The analytic parameter list of one check model."""

    if name == "mlp":
        return _linear_specs("", MLP_WIDTHS, ("float32",) * 4, 2)
    if name == "mixed":
        return _linear_specs("layers.", MIXED_WIDTHS, MIXED_DTYPES, 1)
    if name == "gpt2":
        return gpt2_parameter_specs(config)
    raise DdpBucketError(f"model must be one of {MODEL_NAMES}")


def build_model(name: str, config: GPT2Config, *, seed: int):
    """Build one check model in float32 (``mixed``: float32 and float64)."""

    import torch

    from .training_models import build_training_model

    parameter_specs(name, config)
    torch.manual_seed(seed)
    if name == "gpt2":
        return build_training_model(config, max_parameters=20_000_000)
    if name == "mlp":
        layers = []
        for inputs, outputs in zip(MLP_WIDTHS, MLP_WIDTHS[1:]):
            layers.extend([torch.nn.Linear(inputs, outputs), torch.nn.ReLU()])
        return torch.nn.Sequential(*layers[:-1])

    class MixedMlp(torch.nn.Module):
        """Casts each input to its layer's dtype so both dtypes get gradients."""

        def __init__(self) -> None:
            super().__init__()
            self.layers = torch.nn.ModuleList(
                torch.nn.Linear(inputs, outputs).to(getattr(torch, dtype))
                for inputs, outputs, dtype in zip(
                    MIXED_WIDTHS, MIXED_WIDTHS[1:], MIXED_DTYPES
                )
            )

        def forward(self, inputs):
            hidden = inputs
            for position, layer in enumerate(self.layers):
                hidden = layer(hidden.to(layer.weight.dtype))
                if position < len(self.layers) - 1:
                    hidden = torch.relu(hidden)
            return hidden

    return MixedMlp()


def example_loss(name: str, model, config: GPT2Config, *, seed: int, step: int):
    """One small seeded batch and its scalar float32 loss for a check step."""

    import torch

    from .ddp_metrics import token_nll

    generator = torch.Generator().manual_seed(seed * 1_000_003 + step)
    if name == "gpt2":
        tokens = torch.randint(
            0,
            config.vocab_size,
            (TOKEN_INPUTS, config.context_length + 1),
            generator=generator,
        )
        return token_nll(model(tokens[:, :-1]), tokens[:, 1:]).mean()
    widths = MLP_WIDTHS if name == "mlp" else MIXED_WIDTHS
    inputs = torch.randn(FEATURE_INPUTS, widths[0], generator=generator)
    return model(inputs).float().pow(2).mean()
