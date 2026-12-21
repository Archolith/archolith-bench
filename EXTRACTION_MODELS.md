# Choosing an Extraction Model

> **2026-11-29: bench prototype, not Menhir.** `extraction-bench` replays a bench copy of the
> extraction pipeline with its own prompts and corpus, not Menhir's code. Treat the numbers below
> as a model shortlist, not Menhir results; confirm a choice with an LME build, which runs
> Menhir's real ingest.

Graph-memory systems (menhir / Graphiti and similar) turn each conversation turn into
graph structure with a **multi-call LLM pipeline per episode**: extract entities →
resolve/dedupe them against the existing graph → extract edges/facts. At scale that is
hundreds of thousands of small, structured-JSON calls, so the choice of *extraction
model* is a real speed / cost / quality decision — not a place to default to whatever
you use for chat.

This page is the data behind that decision. Everything here is measured with
[`archolith-bench extraction-bench`](#reproduce-it), which replays the actual 3-call
pipeline over a conversation corpus against any OpenAI-compatible model.

## TL;DR

- **Quality is basically a tie** among capable small models — entity/relation extraction
  is an easy, structured task. So the decision is **speed and cost**, not accuracy.
- **Best all-round: `gpt-4.1-nano`** — ~0.5 s/call, ~$0.09 per 1k episodes, native
  structured output, no rate-limit walls.
- **Cheapest when measured: `deepseek-v4-flash`** — ~$0.05 per 1k episodes thanks to aggressive prompt
  caching (the repeated system-prompt + schema prefix is ~free), but the slowest of the
  mainstream options.
- **Fastest: Groq `llama-3.3-70b`** on LPU hardware (~3× nano), but pricier per token and
  the free tier can't sustain a production run.
- **Avoid for extraction:** reasoning models (gpt-5-nano/mini, default Gemini-Flash
  thinking) — they "think" before answering, which is wasted latency for structured
  extraction. Disable thinking if you must use them (see below).

## What we measure

Per model the simulation runs the real backend pipeline — **3 calls per episode** over a
multi-episode corpus (so the entity-resolution context grows like production) — and
reports:

- **`call_p50` / `call_p95`** — per-call latency distribution (the tail matters: some
  providers spike to 10–20 s under load).
- **`ep_avg`, `ep/s`** — per-episode latency and throughput.
- **`ent_rec` / `fact_rec`** — entity and fact recall vs a gold set.
- **`json`** — valid-JSON rate (does it return parseable structured output at all).
- **`cacheHit` / `$/1k_ep`** — measured prompt-cache hit rate and estimated cost per 1,000
  episodes using the real cache hit/miss split and published pricing.

## Results

**Price change (2026-12-21):** DeepSeek's prices have risen since the June 2026 measurements: at today's off-peak rates its $0.05/1k is somewhere in $0.05-0.11, and peak hours cost double, so it is no longer clearly cheaper than `gpt-4.1-nano`.

Measured June 2026, `--repeats 2` (cold cache unless noted); costs use the prices of that date. Latency is provider- and
load-dependent; re-run for your own region/tier.

| model | provider | call p50 | ep_avg | ent_rec | fact_rec | cache hit | $/1k ep |
|-------|----------|---------:|-------:|--------:|---------:|----------:|--------:|
| gpt-oss-120b | Cerebras (wafer) | **0.30 s** | 0.98 s | 1.00 | **0.40** | 56% | $0.77 |
| **llama-3.3-70b** | Groq (LPU) | 0.35 s | **1.10 s** | 1.00 | 0.80 | – | $0.53 |
| **gpt-4.1-nano** | OpenAI | 0.54 s | 1.72 s | 0.90 | 0.80 | 0% | **$0.10** |
| **gemini-3.1-flash-lite** | Google | 0.63 s | 1.95 s | **1.00** | **0.90** | 0% | $0.20 |
| gpt-4.1-mini | OpenAI | 0.81 s | 2.55 s | 1.00 | 0.85 | 0% | $0.32 |
| gpt-4o-mini | OpenAI | 0.89 s | 2.85 s | 1.00 | 0.80 | 0% | $0.12 |
| **deepseek-v4-flash** | DeepSeek | 1.19 s | 3.52 s | 1.00 | 0.80 | **74%** | **$0.05** |
| gpt-5-nano (thinking off) | OpenAI | 1.20 s | 4.07 s | 0.80 | 0.90 | 0% | $0.11 |
| gpt-5-mini (thinking off) | OpenAI | 1.39 s | 4.81 s | 1.00 | 0.85 | 0% | $0.46 |
| gemini-2.5-flash | Google | 1.52 s | 4.74 s | 1.00 | **0.40** | 0% | $0.27 |
| gemini-3.5-flash | Google | 3.41 s | 10.6 s | **0.05** | 0.20 | 0% | – |
| local qwen3.5-9b | LM Studio (self-hosted) | 4.56 s | ~14 s | 1.00 | 0.80 | – | **$0** |

The Gemini generations diverge sharply for this task: **`gemini-3.1-flash-lite` is a
front-runner on speed and quality** — nano-class speed (0.63 s) with the best fact recall
measured (0.90) and 100% valid JSON — while the heavier `gemini-2.5-flash` /
`gemini-3.5-flash` are slow and weak (3.5-flash collapses to 0.05 entity recall, likely
thinking-heavy and non-conforming). For extraction, pick the **Flash-Lite** line, not full
Flash.

But note **3.1-flash-lite costs ~2× nano** ($0.20 vs $0.10 per 1k episodes). Gemini 3.x is
priced well above 2.5: input $0.25, cached $0.025, **output $1.50** per 1M (Global; +10%
non-global from 2026-07-01). The output rate dominates extraction cost and — per Google's
schedule — **bills reasoning tokens as output**, and output can't be cached, so the input
cache discount only partially helps. So `3.1-flash-lite` is the **quality** pick; `gpt-4.1-nano`
is the **value** pick at half the cost for a small fact-recall trade.

> `cacheHit` is measured cold here; in production the repeated system-prompt + schema
> prefix warms the cache and pushes cost lower — most for providers with a deep cache
> discount (DeepSeek, Gemini, Groq).

### Via OpenRouter gateway (one key, many open-weight models)

OpenRouter routes a single key to dozens of providers. Its **`:free` tier is unusable for
benchmarking** — the shared free upstreams (Venice, etc.) return instant `429 temporarily
rate-limited upstream`, so a few-second backoff can't get a clean run. **Paid routes** cost
a fraction of a cent (this whole table: **$0.01**) and respond reliably.

Measured June 2026, `--repeats 2`. **Latency includes gateway routing overhead and is NOT
comparable to the direct-provider table above** (e.g. `llama-3.3-70b` is 0.35 s direct on
Groq vs 1.30 s routed here). Use OpenRouter for **quality/cost screening**, not latency.

| model | call p50 | json | ent_rec | fact_rec | $/1k ep | verdict |
|-------|---------:|-----:|--------:|---------:|--------:|---------|
| **qwen3-next-80b** | 0.85 s | 100% | 1.00 | **0.85** | $0.22 | quality standout — gemini-3.1 tier |
| **llama-3.3-70b** | 1.30 s | 100% | 1.00 | 0.75 | **$0.08** | cheap + solid open-weight |
| gemma-4-31b | 1.72 s | 93% | 1.00 | 0.70 | $0.10 | decent, but 25 s p95 tail (unreliable) |
| gpt-oss-120b | 3.64 s | 87% | 1.00 | 0.45 | $0.14 | weak facts (see below); 10× cheaper than Cerebras |
| gpt-oss-20b | 2.26 s | 77% | 0.80 | 0.40 | $0.13 | weak facts + sub-100% JSON |
| llama-3.2-3b | 0.54 s | **0%** | 0.00 | 0.00 | $0.22 | too small — can't conform to schema |

**Cross-provider validation:** `gpt-oss-120b` posts **0.45 fact recall here vs 0.40 on
Cerebras** — the weak relationship extraction is a *model trait*, not a provider artifact,
so it's disqualified for graph memory regardless of who hosts it. OpenRouter routes it **10×
cheaper** than Cerebras ($0.14 vs $0.77), erasing Cerebras's only advantage once latency is
off the table. **`qwen3-next-80b`** is the real find: 0.85 fact recall at $0.22/1k — a
credible open-weight alternative to `gemini-3.1-flash-lite`. None of these beat `gpt-4.1-nano`
($0.10/0.80) or `deepseek` ($0.05/0.80) on the value frontier.

## Pricing (USD per 1M tokens)

The cached-input rate is what makes a repetitive-prefix workload cheap — every extraction
call repeats the same system prompt and JSON schema.

| model | cache-hit in | input | output |
|-------|-------------:|------:|-------:|
| gpt-5-nano | $0.005 | $0.05 | $0.40 |
| gpt-5-mini | $0.025 | $0.25 | $2.00 |
| gpt-4.1-nano | $0.025 | $0.10 | $0.40 |
| gpt-4.1-mini | $0.10 | $0.40 | $1.60 |
| gpt-4o-mini | $0.075 | $0.15 | $0.60 |
| deepseek-flash (alias deepseek-v4-flash), off-peak, 2026-12-21 | **$0.003** | $0.15 | $0.60 |
| gemini-3.1-flash-lite | $0.025 | $0.25 | **$1.50** |
| gemini-3.5-flash | $0.15 | $1.50 | $9.00 |
| gemini-2.5-flash-lite | $0.01 | $0.10 | $0.40 |
| gemini-2.5-flash | $0.03 | $0.30 | $2.50 |
| groq llama-3.1-8b | $0.025 | $0.05 | $0.08 |
| groq llama-3.3-70b | $0.295 | $0.59 | $0.79 |
| groq gpt-oss-20b | $0.0375 | $0.075 | $0.30 |

Sources: OpenAI, [DeepSeek](https://api-docs.deepseek.com/quick_start/pricing/),
[Google](https://cloud.google.com/gemini-enterprise-agent-platform/generative-ai/pricing),
[Groq](https://groq.com/pricing). Always confirm against the provider — prices move.

## Key findings

### 1. Quality is a tie — optimize for speed and cost
Every capable small model hit ~0.9–1.0 entity recall and ~0.8 fact recall with 100% valid
JSON. Extraction is a structured, low-creativity task; you do not need a frontier model.

### 2. Caching flips the cost ranking
DeepSeek looks mid-priced on paper ($0.14/1M input) but is the **cheapest in practice**:
its cache-hit rate of ~$0.0028/1M is **50× cheaper**, and our workload caches ~70%+ of
input (stable system prompt + schema). If a provider has a deep cache tier, structure the
prompt so the **stable parts are the prefix** and the variable episode text comes last.

### 3. Reasoning models are the wrong tool — disable thinking
`gpt-5-nano` spends ~450 "reasoning" tokens before answering a trivial extraction, costing
~4.3 s/call. Turning thinking off recovers most of the speed:

| flag | effect |
|------|--------|
| OpenAI gpt-5 / o-series | `reasoning_effort: "minimal"` → reasoning tokens 448 → 0, 4.3 s → 1.1 s |
| Gemini 2.5 | `thinking_budget: 0` (Flash thinks by default; Flash-Lite does not) |
| DeepSeek v4 | `thinking: {"type": "disabled"}` (the only accepted form) |

Even with thinking off, gpt-5-nano (1.2 s/call) stayed ~2× slower than gpt-4.1-nano with
*lower* entity recall — so for this task plain `gpt-4.1-nano` wins.

### 4. Structured-output support varies — and breaks silently
- **DeepSeek** rejects the `json_schema` response format entirely (HTTP 400 "unavailable").
  Use `response_format: json_object` **and put the schema in the prompt**, or it returns
  generic JSON and extracts *zero* entities.
- **Groq `gpt-oss-20b`** is the opposite: it works under `json_schema` (a single call was
  perfect, ~0.46 s — faster than nano) but **400s under the `json_object` fallback**, and
  on the harder resolution/edge schemas its valid-JSON rate dropped to ~53% (a 20B model
  conforming less reliably to strict schemas, compounded by free-tier 429s). Fast and
  cheap, but needs the paid tier and validation tuning before trusting it.
- **OpenAI / Gemini** support `json_schema` natively and were the most reliable.

A robust harness must (a) probe `json_schema` vs `json_object` per model and (b) tolerate
a single failed call (rate limit, transient, or non-conforming output) without aborting
the whole run — the `json` column then surfaces a model's real structured-output
reliability instead of hiding it behind a crash.

A good harness probes this per-model (try `json_schema`, fall back to `json_object` +
schema-in-prompt) rather than trusting a spec sheet.

### 5. Local / self-hosted is free and private — but throughput-bound
A local ~9B Qwen in LM Studio matched the cloud models on quality (1.00 entity / 0.80
fact recall, 100% valid JSON via native `json_schema`) at **$0 marginal cost and no rate
limits**. The trade-off is speed: ~4.5 s/call (~40–50 tok/s on consumer hardware) →
~14 s/episode, roughly 8× slower than `gpt-4.1-nano`. Excellent for privacy-sensitive,
offline, or cost-capped workloads at small/medium scale; throughput-limited for very
large runs unless you batch across more local GPUs. Point any OpenAI-compatible local
server (LM Studio, llama.cpp, vLLM, Ollama) at the harness to measure your own box.

### 6. Speed leaders need a paid tier
Groq's LPU (`llama-3.3-70b` at 0.35 s/call) and Cerebras's wafer-scale engine are the
fastest by far, but Groq's **free tier is 30 RPM / 6,000 TPM / 14,400 RPD** — the 6K
tokens/minute cap is the real ceiling for schema-heavy calls and 429s quickly. A
production-scale run (hundreds of thousands of calls) needs the paid Developer tier.

### 7. Fastest is not best: Cerebras `gpt-oss-120b`
Cerebras posts the **lowest call latency we measured (0.30 s p50)** and 100% valid JSON via
native `json_schema`, but **fact recall sits at 0.40** — half of nano/deepseek/gemini
(0.80–0.90), stable across 20 episodes. For graph memory, edge/fact extraction *is* the
job, so a perfect-entity / weak-relationship model is disqualified despite the speed. It's
also pricey ($0.77/1k, ~8× nano). The preview `zai-glm-4.7` was worse — 33% valid JSON,
zero recall, $2.26/1k. **Lesson: benchmark on the actual multi-call pipeline, not tokens/sec.**
Note: Cerebras pay-as-you-go exposes only `gpt-oss-120b` and `zai-glm-4.7`; Llama/Qwen are
gated behind enterprise *dedicated endpoints*, not the standard API.

## Recommendation

| if you want… | pick | notes |
|--------------|------|-------|
| **Best value** | `gpt-4.1-nano` | nano-class speed, ~$0.10/1k, reliable json_schema |
| **Best quality** | `gemini-3.1-flash-lite` | same speed, best fact recall (0.90), but ~2× the cost ($0.20/1k, $1.50 output) |
| **Best open-weight** | `qwen3-next-80b` (via OpenRouter) | 0.85 fact recall, 100% JSON, $0.22/1k; gemini-3.1 tier without Google |
| **Lowest cost at scale** | `gpt-4.1-nano` or `deepseek-v4-flash` | re-measure at current DeepSeek prices (see the price change note); DeepSeek is slower; needs json_object + schema-in-prompt |
| **Lowest latency** | Groq `llama-3.3-70b` (paid tier) | ~3× faster; pay-to-scale |
| **Free / private / offline** | local Qwen ~9B (LM Studio / vLLM / Ollama) | $0, no rate limits, same quality; ~8× slower |
| **All-Google stack** | `gemini-2.5-flash-lite` | cheap; set `thinking_budget: 0`; avoid full Flash for extraction |
| **Avoid** | gpt-5-nano/mini, default Gemini-Flash thinking | reasoning overhead for no quality gain |

## Not yet tested (PRs welcome)

**OpenRouter is now wired** (`OPENROUTER_API_KEY`) — one key reaches dozens of providers, so
the easiest way to add a model is a paid OpenRouter route (the `:free` tier is too
upstream-throttled to benchmark). Already covered there: `qwen3-next-80b`, `llama-3.3-70b`,
`gemma-4-31b`, `gpt-oss-20b/120b`, `llama-3.2-3b`.

Still open:

- **Mistral** `ministral-3b/8b`, **Llama-4 Scout**, **Gemma 4** larger variants — small, fast, cheap.
- **Groq `gpt-oss-120b`** direct — the 20B was fast but sub-100% valid-JSON; the 120B on
  Groq's LPU may pair conformance with low latency (OpenRouter's route is slow at 3.6 s).

Tested and rejected: **Cerebras `gpt-oss-120b`** (fastest at 0.30 s but 0.40 fact recall,
$0.77/1k) and **`zai-glm-4.7`** (33% valid JSON) — see finding #7. **Gemini 2.5 Flash-Lite**
now confirmed to accept `reasoning_effort: "none"` (thinking off) on the OpenAI-compat
endpoint, valid JSON. **gpt-5-nano rejects `reasoning_effort: "none"` (HTTP 400)** — only
`minimal` works; full `none` exists on GPT-5.1/5.2 only. **Gemini 3.x reasoning cannot be
disabled** (flag silently ignored), but it isn't thinking heavily anyway, so its cost is the
output rate, not reasoning overhead.

## Reproduce it

```sh
# Keys are read from env or your menhir/.env; fast providers auto-enable when present.
export OPENAI_API_KEY=...        # GROQ_API_KEY / GEMINI_API_KEY / CEREBRAS_API_KEY optional
archolith-bench extraction-bench --repeats 2
archolith-bench extraction-bench --repeats 2 --exclude gpt-5   # skip slow reasoning models
```

The harness replays the real 3-call pipeline, mirrors the menhir path (json_schema with a
json_object + schema-in-prompt fallback, thinking disabled per provider), and reports the
speed / quality / cache-aware-cost table above. Numbers are latency- and tier-dependent —
**run it for your own keys and region before committing to a model.**
