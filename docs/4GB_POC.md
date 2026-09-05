# 4GB VRAM — Khuyen dung cho POC local

> May 4GB VRAM (nhu GTX 1650 / RTX 3050 Laptop) van chay duoc — dung model 3B Q4. Repo goc khuyen dung `ollama/llama3.2` (`README:71`, `.env.example:3`).

| VRAM | Model khuyen dung | Dung luong | Domain khuyen dung |
|---|---|---|---|
| 4GB | `ollama/llama3.2:3b` (mac dinh repo) | ~2GB | `emotion` / `text_classify` |
| 4GB | `ollama/gemma2:2b` | ~1.6GB | `emotion` / `text_classify` |
| 4GB | `ollama/qwen2.5:3b` | ~1.9GB | `emotion` / `rust` |

* `factory` 5-class la kho nhat — 3B co the dat 1.0 nhu test `outputs_local/run_20260905_160847` (Accuracy 1.0) nen khong con headroom de chung minh Satipatthana. Dung `emotion` de baseline 0.55-0.65, Phase 2 se thay delta ro hon.

## Len h chay

```bash
ollama pull llama3.2:3b
# Phase 2 - 1 gen smoke (3-4 phut)
python python/loop.py --domain emotion --model ollama/llama3.2:3b --max-generation 1 --num-samples 10 --num-workers 1 --reflection satipatthana --verbose

# A/B 2 gen so baseline vs satipatthana
python python/loop.py --domain emotion --model ollama/llama3.2:3b --max-generation 2 --num-samples 15 --num-workers 1 --reflection baseline --verbose
python python/loop.py --domain emotion --model ollama/llama3.2:3b --max-generation 2 --num-samples 15 --num-workers 1 --reflection satipatthana --verbose
```

> Tip: neu dung OpenRouter free thi doi sang `openrouter/google/gemma-3-4b-it:free` khi `nvidia/nemotron-3.5-lightning:free` het quota 50 req/ngay (loi 429 `free-models-per-day` gap o `run_20260905_163404`).
