"""LoRA over Qwen3.5's linear layers, the recurrent ones too (three layers in four: their qkv, gate and output), saved the way
PEFT saves it, which is what llama.cpp's convert_lora_to_gguf.py reads. The base model's weights are not touched."""
import json
import math
import os

import torch
from safetensors.torch import save_file
from torch import nn

# Not in_proj_a / in_proj_b (16 wide) and not lm_head (it is the embedding).
QWEN2_TARGETS = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')
TARGETS = ('in_proj_qkv', 'in_proj_z', 'out_proj') + QWEN2_TARGETS
ADAPTED = 150  # in Qwen3.5-0.8B: 18 recurrent layers x 3, 6 attention layers x 4, 24 MLPs x 3


def target_layout(config):
    if config.model_type == 'qwen2':
        return QWEN2_TARGETS, config.num_hidden_layers * len(QWEN2_TARGETS)
    if config.model_type in ('qwen3_5_text', 'qwen3_5'):
        return TARGETS, ADAPTED
    raise ValueError(f'LoRA is not supported for {config.model_type}')


class LoraLinear(nn.Module):
    """base(x) + scale * B(A(x)); B starts at zero, so it starts as base(x)."""

    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.lora_A = nn.Parameter(torch.zeros(rank, base.in_features, dtype=torch.float32, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x):
        y = self.base(x)
        z = nn.functional.linear(nn.functional.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype))
        return y + self.scale * z.to(y.dtype)


def add(model, rank, alpha):
    """Freezes the model and adds the adapter; returns the adapted module names."""
    targets, expected = target_layout(model.config)
    names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and n.rsplit('.', 1)[-1] in targets]
    if len(names) != expected or not names:
        raise ValueError(f'{model.config.model_type}: found {len(names)} LoRA projections, expected {expected}')
    for p in model.parameters():
        p.requires_grad_(False)
    for n in names:
        parent, leaf = model.get_submodule(n.rsplit('.', 1)[0]), n.rsplit('.', 1)[1]
        setattr(parent, leaf, LoraLinear(getattr(parent, leaf), rank, alpha))
    return names


def save(model, names, rank, alpha, base, where):
    """adapter_model.safetensors and adapter_config.json, as PEFT writes them."""
    os.makedirs(where, exist_ok=True)
    out = {}
    for n in names:
        m = model.get_submodule(n)
        out[f'base_model.model.{n}.lora_A.weight'] = m.lora_A.detach().cpu().float().contiguous()
        out[f'base_model.model.{n}.lora_B.weight'] = m.lora_B.detach().cpu().float().contiguous()
    save_file(out, os.path.join(where, 'adapter_model.safetensors'), metadata={'format': 'pt'})
    targets, _ = target_layout(model.config)
    json.dump({'peft_type': 'LORA', 'task_type': 'CAUSAL_LM', 'r': rank, 'lora_alpha': alpha, 'lora_dropout': 0.0, 'bias': 'none',
               'target_modules': list(targets), 'base_model_name_or_path': base}, open(os.path.join(where, 'adapter_config.json'), 'w'), indent=1)
