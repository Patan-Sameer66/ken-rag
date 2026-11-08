# Demos (P13b)

Two demos, per spec v2 §10. Both need a real Ollama with the default embedder and an LLM pulled
(`ken setup`). Record them before launch; the README references `docs/demos/search.gif`.

## 1. Terminal — `search.tape`

```bash
git clone https://github.com/encode/httpx /tmp/httpx    # any well-known repo works
DEMO_REPO=/tmp/httpx vhs docs/demos/search.tape          # writes docs/demos/search.gif
```

Shows `ken add .` → `ken search "where are retries handled"` (cited `path:lines`) → an identifier search →
`ken ask` streaming a cited answer. Keep it under ~25 s; trim sleeps to your machine's speed.

## 2. Agent — Claude Code with ken

Screen-record (or asciinema) this, not scripted, so the tool calls are real:

1. `claude mcp add ken -- ken mcp` in the demo repo (after `ken add .`).
2. Ask Claude Code a conceptual question whose answer is a function with a non-obvious name
   (e.g. in httpx: "where is the decision made to follow a redirect?").
3. The recording should show Claude calling `ken_search`, landing on the right file/lines, and answering.
4. Optional side-by-side: the same question with ken removed (`claude mcp remove ken`) to show the extra
   grep/glob guesses. Use numbers only from `eval/AGENT-BENCH.md`, never from a single recording.

## Checks before publishing

- GIFs < 5 MB, readable at 800 px wide.
- No personal paths, usernames or tokens visible in the recording.
