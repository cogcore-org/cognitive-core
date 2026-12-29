# Running Cognitive Core in Ollama

Use Cognitive Core's pure-GQA `Q4_K_M` GGUF model directly in **Ollama** for zero-cloud, low-hallucination local RAG, policy verification, and agent workflows.

| Ollama Tag | Params | Download | Highlights |
| :--- | :---: | :---: | :--- |
| `hf.co/cogcore/CogCore-1.1-3.5B-Qwen3:Q4_K_M` ★ | `3.46B` | `2.01 GiB` | **Clean-room `v1.1`:** `73.6%` `S_swap` (`+13.1 pp` vs. matched dense control), `4.5%` false refusal, `95.6%` specificity, `100%` `SciFact`/`VitaminC` `FAE`, `92.0%` `BFCL` |
| `hf.co/cogcore/CogCore-1.0-3.5B-Qwen3:Q4_K_M` | `3.46B` | `2.01 GiB` | Prior `v1.0` multi-format GGUF (`2.3%` `ConFiQA` override, `75.0%` `AbstentionBench`) |

## Option 1 — One-Line Direct Run

```bash
ollama run hf.co/cogcore/CogCore-1.1-3.5B-Qwen3:Q4_K_M
```

## Option 2 — Build With Recommended `Modelfile` (`temp=0`, `num_ctx=8192`)

```bash
hf download cogcore/CogCore-1.1-3.5B-Qwen3 cogcore-1.1-3.5b-qwen3-q4_k_m.gguf --local-dir .
ollama create cogcore-1.1 -f examples/ollama/Modelfile.cogcore-1.1-3.5b
ollama run cogcore-1.1
```

## Pair Ollama With Hot-Swappable Cartridges

```bash
cogcore pack examples/use_cases/versioned_policy/security_policy_2026_amended.md \
  -o policy_2026.cartridge --name "Security Policy 2026.2"

cogcore serve \
  --backend http://127.0.0.1:11434/v1 \
  --model cogcore-1.1 \
  --cartridge policy_2026.cartridge \
  --port 8765
```

```bash
curl -s http://127.0.0.1:8765/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"What is the breach notification window?"}]}' | python3 -m json.tool
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8765/v1", api_key="local")
resp = client.chat.completions.create(
    model="cogcore-1.1",
    messages=[{"role": "user", "content": "What is the policy on personal cryptocurrency wallets?"}],
)
print(resp.choices[0].message.content)
# -> Insufficient evidence to answer.
```
