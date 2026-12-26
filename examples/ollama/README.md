# Running Cognitive Core in Ollama

Use Cognitive Core's pure-GQA `Q4_K_M` GGUF models directly in **Ollama** for zero-cloud, low-hallucination local RAG, policy verification, and agent workflows.

## Which GGUF Should I Pick?

| Ollama Tag | Params | Download | Best For |
| :--- | :---: | :---: | :--- |
| `hf.co/cogcore/CogCore-1.3-3.5B-Qwen3:Q4_K_M` | `3.46B` | `2.01 GiB` | **Default laptop pick (`v2.1`)** — `100%` `SciFact` `FAE`, `75.0%` `AbstBench`, `60.0%` `FinBench` CoT, `89%` `BFCL`, `8/8` `cogcore diff` |
| `hf.co/cogcore/CogCore-1.1-3.5B-Qwen3:Q4_K_M` | `3.46B` | `2.01 GiB` | **Strictest compliance** — lowest multi-hop override (`1.0%` override, `93%` missing-hop abstain) |
| `hf.co/cogcore/CogCore-1.1-2.8B-Llama3.2:Q4_K_M` | `2.78B` | `1.73 GiB` | **Smallest edge footprint** — `<2 GB` RAM/disk (`2.0%` override, `77%` BFCL) |

## Option 1 — One-Line Direct Run

```bash
ollama run hf.co/cogcore/CogCore-1.3-3.5B-Qwen3:Q4_K_M
```

## Option 2 — Build With Recommended `Modelfile` (`temp=0`, `num_ctx=8192`)

```bash
hf download cogcore/CogCore-1.3-3.5B-Qwen3 cogcore-1.3-3.5b-qwen3-q4_k_m.gguf --local-dir .
ollama create cogcore-1.3 -f examples/ollama/Modelfile.cogcore-1.3-3.5b
ollama run cogcore-1.3
```

Additional Modelfiles are provided for [`Modelfile.cogcore-1.1-3.5b-strict`](Modelfile.cogcore-1.1-3.5b-strict), [`Modelfile.cogcore-1.1-3.5b-cal`](Modelfile.cogcore-1.1-3.5b-cal), and [`Modelfile.cogcore-1.1-2.8b-llama32`](Modelfile.cogcore-1.1-2.8b-llama32).

## Pair Ollama With Hot-Swappable Cartridges

1. **Pack a local policy PDF, folder, or codebase:**
   ```bash
   cogcore pack examples/use_cases/versioned_policy/security_policy_2026_amended.md \
     -o policy_2026.cartridge --name "Security Policy 2026.2"
   ```
2. **Start the OpenAI-compatible hot-swap proxy in front of Ollama:**
   ```bash
   cogcore serve \
     --backend http://127.0.0.1:11434/v1 \
     --model cogcore-1.3 \
     --cartridge policy_2026.cartridge \
     --port 8765
   ```
3. **Query with `curl`:**
   ```bash
   curl -s http://127.0.0.1:8765/v1/chat/completions \
     -H "Content-Type: application/json" \
     -d '{"messages":[{"role":"user","content":"What is the breach notification window?"}]}' | python3 -m json.tool
   ```
   Expected route & answer:
   ```json
   "cogcore_route": "MOUNT_CARTRIDGE",
   "content": "24 hours"
   ```
4. **Query with the Python OpenAI SDK:**
   ```python
   from openai import OpenAI

   client = OpenAI(base_url="http://127.0.0.1:8765/v1", api_key="local")
   resp = client.chat.completions.create(
       model="cogcore-1.3",
       messages=[{"role":"user","content":"What is the policy on personal cryptocurrency wallets?"}],
   )
   print(resp.choices[0].message.content)
   # -> Insufficient evidence to answer.
   ```

## Troubleshooting

- **Connection refused on `:11434`:** Start Ollama with `ollama serve` in a separate terminal before calling `cogcore serve`.
- **Model guesses instead of abstaining:** Use the Modelfile (`PARAMETER temperature 0`) and ensure `--no-strict-abstain` is **not** set on `cogcore serve`.
- **Large scanned PDFs:** Install `pip install pypdf` or `poppler-utils` (`pdftotext`) for compressed or multi-column PDF extraction.
