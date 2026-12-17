# OSIRIS training

Training runs **inside GitHub Actions**, not on the Android phone.

## Add training data

Put one JSON object per line in `training/train.jsonl`:

```json
{"instruction":"Объясни, что делает команда ...","input":"","output":"Команда ..."}
```

Required: `instruction` (or `prompt`) and `output` (or `response`). Use only data you have rights to use. Remove secrets, tokens, passwords, private messages and personal data. Do not upload model weights or GGUF files.

## Start

GitHub → Actions → **OSIRIS model training** → Run workflow.

- `github-cpu`: uses GitHub-hosted CPU runner; slow, intended for a small smoke run.
- `self-hosted-gpu`: requires your own registered Linux x64 runner with NVIDIA GPU and labels `self-hosted, linux, x64, gpu`.

The trained LoRA adapter and JSON report appear under the workflow run's **Artifacts**. The base checkpoint is Qwen2.5-0.5B-Instruct. This produces a LoRA adapter, not a merged GGUF model.

## Run from Termux with one command

Install GitHub CLI and authenticate once (`gh auth login`). Then run:

```sh
gh workflow run train.yml --repo maxs-floger1749/Osirisa --ref main -f runner=github-cpu -f max_steps=100
```

You can change `runner` to `self-hosted-gpu` after registering the GPU runner.
