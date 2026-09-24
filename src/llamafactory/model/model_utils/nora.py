# Copyright 2026 the LlamaFactory team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""NoRA on PEFT's LoRA layers without replacing the pinned PEFT package.

Full NoRA saves an ordinary LoRA adapter containing the effective, normalized A
for inference and a separate raw A tensor file for exact training resumption.
"""

from pathlib import Path
from types import MethodType
from typing import Literal

import torch
from peft.tuners.lora.layer import Linear, LoraLayer, LoraVariant
from peft.utils.other import transpose
from safetensors.torch import load_file, save_file
from torch.nn import functional as F


NoraMode = Literal["none", "init", "full"]
RAW_WEIGHTS_FILE = "nora_raw_A.safetensors"
NORA_EPS = 1e-6


def _effective_a(weight: torch.Tensor) -> torch.Tensor:
    return weight / (torch.linalg.vector_norm(weight, dim=0, keepdim=True) + NORA_EPS)


class NoraLinearVariant(LoraVariant):
    """Normalize each column of LoRA A along the rank dimension on every pass."""

    @staticmethod
    def init(module: Linear, adapter_name: str, **kwargs) -> None:
        return None

    @staticmethod
    def _delta(module: Linear, active_adapter: str) -> torch.Tensor:
        weight_a = _effective_a(module.lora_A[active_adapter].weight)
        weight_b = module.lora_B[active_adapter].weight
        # CPU half precision matmul is not supported on every PyTorch build.
        if weight_a.device.type == "cpu" and weight_a.dtype in (torch.float16, torch.bfloat16):
            delta = weight_b.float() @ weight_a.float()
            delta = delta.to(weight_a.dtype)
        else:
            delta = weight_b @ weight_a

        return transpose(delta, module.fan_in_fan_out) * module.scaling[active_adapter]

    @staticmethod
    def forward(module: Linear, active_adapter: str, x: torch.Tensor, result: torch.Tensor, **kwargs) -> torch.Tensor:
        weight_a = _effective_a(module.lora_A[active_adapter].weight)
        hidden = F.linear(module.lora_dropout[active_adapter](x), weight_a)
        return result + module.lora_B[active_adapter](hidden) * module.scaling[active_adapter]

    @staticmethod
    def merge_safe(module: Linear, active_adapter: str, orig_weight: torch.Tensor) -> torch.Tensor:
        return orig_weight + NoraLinearVariant._delta(module, active_adapter).to(orig_weight.dtype)

    @staticmethod
    def merge_unsafe(module: Linear, active_adapter: str, orig_weight: torch.Tensor) -> None:
        orig_weight.data += NoraLinearVariant._delta(module, active_adapter).to(orig_weight.dtype)

    @staticmethod
    def unmerge(module: Linear, active_adapter: str, orig_weight: torch.Tensor) -> torch.Tensor:
        return orig_weight - NoraLinearVariant._delta(module, active_adapter).to(orig_weight.dtype)


def _adapter_layers(model, adapter_name: str = "default", allow_nora: bool = False) -> dict[str, Linear]:
    layers = {}
    for name, module in model.named_modules():
        if not isinstance(module, LoraLayer):
            continue

        has_adapter = adapter_name in module.lora_A or adapter_name in module.lora_embedding_A
        if not has_adapter:
            continue

        if type(module) is not Linear:
            raise ValueError("NoRA currently supports only unquantized PEFT Linear LoRA layers.")

        variant = module.lora_variant.get(adapter_name)
        if variant is not None and not (allow_nora and isinstance(variant, NoraLinearVariant)):
            raise ValueError("NoRA cannot be combined with DoRA, Arrow, aLoRA, or another LoRA variant.")

        layers[name] = module

    if not layers:
        raise ValueError("NoRA found no compatible PEFT Linear LoRA layers.")

    return layers


def _raw_key(module_name: str, adapter_name: str = "default") -> str:
    return f"{module_name}.lora_A.{adapter_name}.weight"


def _install_save_hook(model, adapter_name: str = "default") -> None:
    if getattr(model, "_nora_save_hook_installed", False):
        return

    original_save_pretrained = model.save_pretrained

    def save_nora_pretrained(self, save_directory, *args, **kwargs):
        layers = _adapter_layers(self, adapter_name, allow_nora=True)
        selected_adapters = kwargs.get("selected_adapters")
        if selected_adapters is not None and selected_adapters != [adapter_name]:
            raise ValueError("Full NoRA currently saves only its single active adapter.")

        raw_weights = {
            _raw_key(name, adapter_name): layer.lora_A[adapter_name].weight.detach().cpu().contiguous().clone()
            for name, layer in layers.items()
        }
        state_dict = dict(kwargs.get("state_dict") or self.state_dict())
        for key, raw in raw_weights.items():
            if key not in state_dict:
                raise ValueError(f"NoRA cannot save an incomplete adapter state: {key} is missing.")

            state_dict[key] = _effective_a(raw).to(state_dict[key].device, dtype=state_dict[key].dtype)

        kwargs["state_dict"] = state_dict
        result = original_save_pretrained(save_directory, *args, **kwargs)
        if kwargs.get("is_main_process", True):
            output_dir = Path(save_directory)
            save_file(raw_weights, str(output_dir / RAW_WEIGHTS_FILE))

        return result

    model.save_pretrained = MethodType(save_nora_pretrained, model)
    model._nora_save_hook_installed = True


def _install_load_hook(model, adapter_name: str = "default") -> None:
    if getattr(model, "_nora_load_hook_installed", False):
        return

    original_load_adapter = model.load_adapter

    def load_nora_adapter(self, model_id, loaded_adapter_name, *args, **kwargs):
        result = original_load_adapter(model_id, loaded_adapter_name, *args, **kwargs)
        if loaded_adapter_name == adapter_name:
            resume_nora(self, str(model_id), "full", adapter_name)

        return result

    model.load_adapter = MethodType(load_nora_adapter, model)
    model._nora_load_hook_installed = True


def enable_nora(model, mode: NoraMode, adapter_name: str = "default") -> None:
    """Apply NoRA immediately after a new PEFT adapter has been created."""
    if mode == "none":
        return

    layers = _adapter_layers(model, adapter_name)
    if mode == "init":
        with torch.no_grad():
            for layer in layers.values():
                weight = layer.lora_A[adapter_name].weight
                weight.copy_(_effective_a(weight))
    elif mode == "full":
        for layer in layers.values():
            layer.lora_variant[adapter_name] = NoraLinearVariant()

        _install_save_hook(model, adapter_name)
        _install_load_hook(model, adapter_name)
    else:
        raise ValueError(f"Unknown NoRA mode: {mode}")


def resume_nora(model, adapter_path: str, mode: NoraMode, adapter_name: str = "default") -> None:
    """Restore raw A for full NoRA before resuming the optimizer checkpoint."""
    raw_path = Path(adapter_path) / RAW_WEIGHTS_FILE
    if mode != "full":
        if raw_path.exists():
            raise ValueError("This adapter was trained with full NoRA; set `nora_mode: full` to resume it.")
        return

    if not raw_path.is_file():
        raise ValueError(f"Full NoRA resumption requires {raw_path}.")

    layers = _adapter_layers(model, adapter_name, allow_nora=True)
    raw_weights = load_file(str(raw_path), device="cpu")
    expected_keys = {_raw_key(name, adapter_name) for name in layers}
    if set(raw_weights) != expected_keys:
        raise ValueError("The saved NoRA raw A tensors do not match this model's LoRA layers.")

    with torch.no_grad():
        for name, layer in layers.items():
            target = layer.lora_A[adapter_name].weight
            target.copy_(raw_weights[_raw_key(name, adapter_name)].to(device=target.device, dtype=target.dtype))

    for layer in layers.values():
        layer.lora_variant[adapter_name] = NoraLinearVariant()

    _install_save_hook(model, adapter_name)
    _install_load_hook(model, adapter_name)
