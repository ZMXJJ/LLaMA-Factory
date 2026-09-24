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

from copy import deepcopy

import pytest
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from peft.tuners.lora.layer import Linear
from torch import nn

from llamafactory.model.model_utils.nora import RAW_WEIGHTS_FILE, enable_nora, resume_nora


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(5, 4, bias=False)

    def forward(self, x):
        return self.linear(x)


def _adapter(base):
    return get_peft_model(deepcopy(base), LoraConfig(r=3, lora_alpha=3, target_modules=["linear"]))


def _layer(model):
    return next(module for module in model.modules() if isinstance(module, Linear))


def test_nora_init_is_standard_lora_after_initialization(tmp_path):
    torch.manual_seed(7)
    base = TinyModel()
    model = _adapter(base)
    enable_nora(model, "init")
    layer = _layer(model)
    weight_a = layer.lora_A["default"].weight
    assert torch.allclose(weight_a.norm(dim=0), torch.ones(5), atol=1e-5)

    x = torch.randn(2, 5)
    assert torch.allclose(model(x), base(x), atol=1e-6)
    with torch.no_grad():
        layer.lora_B["default"].weight.fill_(0.1)

    model.save_pretrained(tmp_path)
    assert not (tmp_path / RAW_WEIGHTS_FILE).exists()
    loaded = PeftModel.from_pretrained(deepcopy(base), tmp_path)
    assert torch.allclose(model(x), loaded(x), atol=1e-6)


def test_full_nora_forward_gradient_merge_and_resume(tmp_path):
    torch.manual_seed(9)
    base = TinyModel()
    model = _adapter(base)
    enable_nora(model, "full")
    layer = _layer(model)
    with torch.no_grad():
        layer.lora_B["default"].weight.normal_(std=0.1)

    x = torch.randn(2, 5)
    actual = model(x)
    raw_a = layer.lora_A["default"].weight
    effective_a = raw_a / (raw_a.norm(dim=0, keepdim=True) + 1e-6)
    expected = base(x) + nn.functional.linear(nn.functional.linear(x, effective_a), layer.lora_B["default"].weight)
    assert torch.allclose(actual, expected, atol=1e-6)

    actual.square().sum().backward()
    assert raw_a.grad is not None and torch.isfinite(raw_a.grad).all()
    assert raw_a.grad.abs().sum() > 0

    torch.optim.SGD(model.parameters(), lr=0.05).step()
    actual = model(x)

    model.save_pretrained(tmp_path)
    assert (tmp_path / RAW_WEIGHTS_FILE).exists()
    trainer_save = tmp_path / "trainer_state_dict"
    model.save_pretrained(trainer_save, state_dict=model.state_dict())
    assert (trainer_save / RAW_WEIGHTS_FILE).exists()
    assert torch.allclose(PeftModel.from_pretrained(deepcopy(base), trainer_save)(x), model(x), atol=1e-6)

    loaded = PeftModel.from_pretrained(deepcopy(base), tmp_path, is_trainable=True)
    assert torch.allclose(model(x), loaded(x), atol=1e-6)  # exported adapter is ordinary LoRA
    with pytest.raises(ValueError, match="nora_mode: full"):
        resume_nora(loaded, str(tmp_path), "none")

    resume_nora(loaded, str(tmp_path), "full")
    assert torch.allclose(_layer(loaded).lora_A["default"].weight, raw_a)
    assert torch.allclose(model(x), loaded(x), atol=1e-6)
    with torch.no_grad():
        _layer(loaded).lora_A["default"].weight.zero_()

    loaded.load_adapter(tmp_path, "default", is_trainable=True)  # Trainer checkpoint resume path
    assert torch.allclose(_layer(loaded).lora_A["default"].weight, raw_a)
    merged = loaded.merge_and_unload()
    assert torch.allclose(model(x), merged(x), atol=1e-6)
