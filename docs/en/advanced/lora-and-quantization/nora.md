# NoRA fine-tuning

This branch implements the two modes described in [Normalized Low-Rank Adaptation](https://arxiv.org/abs/2608.31036) using the PEFT version already required by LLaMA-Factory. NoRA normalizes each column of the LoRA down-projection matrix `A` along the rank dimension.

Set `nora_mode` in a LoRA training configuration:

| Value | Behavior | Adapter format |
|---|---|---|
| `none` | Ordinary LoRA (default) | Standard PEFT LoRA |
| `init` | Normalize `A` once when creating a new adapter, then train as LoRA | Standard PEFT LoRA |
| `full` | Use normalized `A` on each forward pass and when merging | Standard effective LoRA weights for inference, plus `nora_raw_A.safetensors` for training resumption |

Run the [example configuration](../../../../examples/extras/nora/qwen3_nora_sft.yaml):

```bash
llamafactory-cli train examples/extras/nora/qwen3_nora_sft.yaml
```

The example uses `nora_mode: init`. To test continuous NoRA, set `nora_mode: full` and use a separate `output_dir`. For a controlled comparison, use identical data, target modules, rank, alpha, learning rate, and training budget for LoRA, NoRA-init, and full NoRA. The paper and the PEFT maintainer's reproduction used different configurations and do not establish a general gain.

## Saving and resuming full NoRA

Full NoRA has a raw trainable `A` and an effective `A_eff = A / (||A||_col + 1e-6)`. Checkpoint adapter weights store `A_eff`, so an ordinary PEFT LoRA loader can perform inference. `nora_raw_A.safetensors` stores the raw `A` needed to continue full NoRA training. Keep both files together with the optimizer checkpoint. Use `nora_mode: full` when resuming; this branch restores raw `A` after the PEFT adapter is loaded. Resuming that checkpoint as ordinary LoRA is rejected when the sidecar is present.

For a model-only continuation, set `adapter_name_or_path` to a local full NoRA adapter directory and `nora_mode: full`. For a complete Trainer checkpoint continuation, also set `resume_from_checkpoint` to the checkpoint directory. The PEFT adapter loader in this branch restores raw `A` after Trainer reloads the effective adapter weights.

## Current scope

- Full NoRA is limited to PEFT's ordinary, unquantized `Linear` LoRA layers. It rejects bitsandbytes 4/8-bit QLoRA, embeddings, convolutional LoRA, DoRA, aLoRA, and Arrow variants. NoRA-init has the same target-layer restriction in this branch.
- NoRA is not wired into Unsloth, KTransformers, or DeepSpeed ZeRO-3 paths.
- The implementation currently handles one active adapter named `default`. The raw A sidecar is local to the saved adapter directory. Hub-only full NoRA resumption and sharded state dicts have not been validated.
- Unit tests cover initial normalization, full-mode forward and gradients, standard inference loading, raw-A resumption, and merge equivalence on a small CPU model. Full LLaMA-Factory SFT on a target model remains to be validated.

Official PEFT does not yet expose a NoRA option in its `LoraConfig`; [upstream PR #3637](https://github.com/huggingface/peft/pull/3637) remains open. This branch therefore keeps the pinned PEFT dependency and installs a local LoRA variant at adapter creation time.
