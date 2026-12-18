# Copyright 2026 Google LLC.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Adapted from Google's inference notebook. Added lazy, frozen, revision-pinned adapters."""
import json
import numpy as np
import torch
from torch import nn
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import load_file
from .zero_shot import Bundle, Generation

MODEL = "google/cellgemma-e4b"


class ExpressionDecoder(nn.Module):
    """MLP that reconstructs expression deltas from rank features and baseline expression.

    Concatenates the baseline `control_expression` to the feature vector (`input_dim + 1`),
    applies `BatchNorm1d`, passes the result through the MLP, and softly clamps negative
    deltas so that `baseline + delta >= 0`.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list[int],
        max_exp_arg: float = 88.0,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers, d = [self.bn0], input_dim + 1
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(
        self, features: torch.Tensor, control_expression: torch.Tensor
    ) -> torch.Tensor:
        eps, ctrl = 1e-6, control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


class ReferenceDecoder:
    def __init__(self, config, weights, revision):
        self.identity = f"k562@{revision}"
        self.net = ExpressionDecoder(config["input_dim"], config["hidden_dims"])
        self.net.load_state_dict(load_file(weights, device="cpu"))
        self.net.eval().requires_grad_(False)

    @torch.inference_mode()
    def reconstruct(self, up, down, baseline):
        ids = up + down
        features = [[direction, rank, len(up), len(down)] + [0.] * 7 + [1.]
                    for direction, items in ((1., up), (0., down))
                    for rank, _ in enumerate(items)]
        base = baseline.astype(np.float32, copy=True)
        delta = self.net(torch.tensor(features, dtype=torch.float32),
                         torch.from_numpy(base[ids])).flatten().numpy()
        base[ids] += delta
        return np.maximum(base, 0)


class FrozenCellGemma:
    """Weights load only on an uncached call, with gradients disabled."""
    def __init__(self, revision):
        import transformers
        self.revision = revision
        self.identity = (f"{MODEL}@{revision}/bf16/temp0.7/"
                         f"transformers-{transformers.__version__}/torch-{torch.__version__}")
        self.model = None

    def _load(self):
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Select a BF16 CUDA runtime, e.g. the 40 GB A100 in Colab.")
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=self.revision)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL, revision=self.revision, dtype=torch.bfloat16, device_map={"": 0}
        ).eval().requires_grad_(False)

    @torch.inference_mode()
    def generate(self, prompt, seed, limit):
        if self.model is None:
            self._load()
        tok = self.tokenizer
        text = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
        batch = tok(text, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        n = batch["input_ids"].shape[1]
        if n + limit > 16384:
            raise ValueError("Input plus output budget exceeds the 16K context")
        stops = [tok.eos_token_id, tok.convert_tokens_to_ids("<turn|>")]
        torch.manual_seed(seed)
        out = self.model.generate(**batch, max_new_tokens=limit, temperature=0.7,
                                  do_sample=True, pad_token_id=tok.pad_token_id,
                                  eos_token_id=stops)[0, n:]
        complete = len(out) > 0 and int(out[-1]) in stops
        return Generation(tok.decode(out, skip_special_tokens=True).strip(), complete)


def frozen_bundle(revision=None):
    """Pin the checkpoint, KG, global shifts and decoder to one Hub commit."""
    sha = HfApi().model_info(MODEL, revision=revision or "main").sha
    if not sha:
        raise RuntimeError("Cannot resolve CellGemma revision")

    def file(path):
        return hf_hub_download(MODEL, path, revision=sha)

    def read(path):
        with open(file(path), encoding="utf8") as f:
            return json.load(f)

    prefix = "decoders/k562/"
    decoder = ReferenceDecoder(read(prefix+"config.json"), file(prefix+"model.safetensors"), sha)
    shift = {k.upper(): float(v) for k, v in read(prefix+"mean_delta_global.json").items()}
    descriptions = {k.upper(): v for k, v in read("kg_sentences.json").items()
                    if isinstance(v, str) and v.strip()}
    return Bundle(FrozenCellGemma(sha), decoder, shift, descriptions)
