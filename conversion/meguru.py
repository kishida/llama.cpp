from __future__ import annotations

import json

from pathlib import Path
from typing import Any, Iterable, TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor

from .base import ModelBase, TextModel, gguf, logger


# Meguru (https://huggingface.co/alfredplpl/Meguru-CPU-1.54B-A0.1B) ships a bare config.json
# without "architectures", together with its own moe.py / engine.py.
def _is_meguru_checkpoint(dir_model: Path) -> bool:
    config = dir_model / "config.json"
    if not config.is_file() or not (dir_model / "moe.py").is_file():
        return False
    with open(config, "r", encoding="utf-8") as f:
        hparams = json.load(f)
    return "architectures" not in hparams and all(k in hparams for k in ("layers", "width", "experts", "expert_width", "loop_repeats"))


@ModelBase.register_hparams_loader(_is_meguru_checkpoint)
def _load_meguru_hparams(dir_model: Path) -> dict[str, Any]:
    logger.info("gguf: detected Meguru looped MoE checkpoint")
    with open(dir_model / "config.json", "r", encoding="utf-8") as f:
        hparams = json.load(f)
    hparams["architectures"] = ["MeguruForCausalLM"]
    hparams["num_hidden_layers"] = hparams["layers"]
    return hparams


@ModelBase.register("MeguruForCausalLM")
@ModelBase.example("alfredplpl/Meguru-CPU-1.54B-A0.1B")
class MeguruModel(TextModel):
    """Decoder-only MoE with depth recurrence over its middle blocks.

    Block order: entry blocks [0, 2), the middle blocks [2, layers - 2) repeated
    loop_repeats times with shared weights, then the exit blocks [layers - 2, layers).
    """
    model_arch = gguf.MODEL_ARCH.MEGURU

    # chat format of engine.py (ChatModel.encode_prompt)
    _CHAT_TEMPLATE = (
        "{%- for message in messages -%}"
        "{%- if message['role'] == 'user' -%}"
        "{{ '### ユーザー\\n' + (message['content'] | trim) + '\\n\\n' }}"
        "{%- elif message['role'] == 'assistant' -%}"
        "{{ '### アシスタント\\n' + message['content'] + '\\n\\n' }}"
        "{%- endif -%}"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}"
        "{{ '### アシスタント\\n' }}"
        "{%- endif -%}"
    )

    def set_vocab(self):
        # byte-level BPE with the GPT-2 split regex; read tokenizer.json directly
        # since the repo has no tokenizer_config.json for AutoTokenizer
        with open(self.dir_model / "tokenizer.json", "r", encoding="utf-8") as f:
            tokenizer = json.load(f)

        model = tokenizer["model"]
        assert model["type"] == "BPE"
        pre = tokenizer.get("pre_tokenizer") or {}
        assert pre.get("type") == "ByteLevel" and pre.get("use_regex", True), f"unexpected pre-tokenizer {pre}"

        vocab_size = self.hparams["vocab_size"]
        reverse_vocab = {i: t for t, i in model["vocab"].items()}
        special_ids = {t["id"] for t in tokenizer.get("added_tokens", []) if t.get("special")}

        tokens: list[str] = []
        toktypes: list[int] = []
        for i in range(vocab_size):
            if i not in reverse_vocab:
                tokens.append(f"[PAD{i}]")
                toktypes.append(gguf.TokenType.UNUSED)
            else:
                tokens.append(reverse_vocab[i])
                toktypes.append(gguf.TokenType.CONTROL if i in special_ids else gguf.TokenType.NORMAL)

        merges = [m if isinstance(m, str) else " ".join(m) for m in model["merges"]]

        eos = model["vocab"]["<|endoftext|>"]

        self.gguf_writer.add_tokenizer_model("gpt2")
        self.gguf_writer.add_tokenizer_pre("gpt-2")
        self.gguf_writer.add_token_list(tokens)
        self.gguf_writer.add_token_types(toktypes)
        self.gguf_writer.add_token_merges(merges)
        self.gguf_writer.add_bos_token_id(eos)
        self.gguf_writer.add_eos_token_id(eos)
        self.gguf_writer.add_add_bos_token(False)
        self.gguf_writer.add_chat_template(self._CHAT_TEMPLATE)

    def set_gguf_parameters(self):
        hp = self.hparams
        n_layers = hp["layers"]
        loops = hp.get("loop_repeats", 1)

        self.gguf_writer.add_block_count(n_layers)
        self.gguf_writer.add_context_length(hp["context_length"])
        self.gguf_writer.add_embedding_length(hp["width"])
        self.gguf_writer.add_feed_forward_length(hp["expert_width"])
        self.gguf_writer.add_expert_feed_forward_length(hp["expert_width"])
        self.gguf_writer.add_head_count(hp["heads"])
        self.gguf_writer.add_head_count_kv(hp["heads"])
        self.gguf_writer.add_expert_count(hp["experts"])
        self.gguf_writer.add_expert_used_count(hp["experts_per_token"])
        # router: top-k on the raw logits, then softmax over the selected logits
        # (SOFTMAX_WEIGHT; the loader uses it when no gating func key is set)
        # torch.nn.RMSNorm(eps=None) uses finfo(float32).eps for the fp32 residual stream
        self.gguf_writer.add_layer_norm_rms_eps(1.1920928955078125e-07)

        if loops > 1:
            self.gguf_writer.add_loop_start(2)
            self.gguf_writer.add_loop_end(n_layers - 2)
        else:
            self.gguf_writer.add_loop_start(0)
            self.gguf_writer.add_loop_end(n_layers)
        self.gguf_writer.add_loop_count(loops)

        self.gguf_writer.add_file_type(self.ftype)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        T = gguf.MODEL_TENSOR

        if name == "embedding.weight":
            yield self.format_tensor_name(T.TOKEN_EMBD), data_torch
            return
        if name == "position.weight":
            yield self.format_tensor_name(T.POS_EMBD), data_torch
            return
        if name == "norm.weight":
            yield self.format_tensor_name(T.OUTPUT_NORM), data_torch
            return

        assert bid is not None and name.startswith(f"blocks.{bid}."), name
        key = name[len(f"blocks.{bid}."):]

        if key == "attn_norm.weight":
            yield self.format_tensor_name(T.ATTN_NORM, bid), data_torch
        elif key == "expert_norm.weight":
            yield self.format_tensor_name(T.FFN_NORM, bid), data_torch
        elif key == "qkv.weight":
            # rows are [q; k; v], each [heads * head_dim]
            yield self.format_tensor_name(T.ATTN_QKV, bid), data_torch
        elif key == "attn_out.weight":
            yield self.format_tensor_name(T.ATTN_OUT, bid), data_torch
        elif key == "experts.router.weight":
            yield self.format_tensor_name(T.FFN_GATE_INP, bid), data_torch
        elif key == "experts.gate_up":
            # [n_expert, n_embd, 2 * n_ff] used as x @ gate_up[e], gate first
            n_ff = self.hparams["expert_width"]
            gate = data_torch[:, :, :n_ff].transpose(1, 2).contiguous()
            up   = data_torch[:, :, n_ff:].transpose(1, 2).contiguous()
            yield self.format_tensor_name(T.FFN_GATE_EXP, bid), gate
            yield self.format_tensor_name(T.FFN_UP_EXP,   bid), up
        elif key == "experts.down":
            # [n_expert, n_ff, n_embd] used as h @ down[e]
            yield self.format_tensor_name(T.FFN_DOWN_EXP, bid), data_torch.transpose(1, 2).contiguous()
        else:
            raise ValueError(f"Unexpected tensor {name}")
