# Turn chat orders into catalog order lines

Many small shops, kitchens and wholesalers take orders over chat. An order
arrives as a voice note, a photo of a handwritten list or a bill, or a typed
message that mixes languages and spellings. This example turns each of them
into order lines against a product catalog, with a product code, a quantity,
a unit and an amount, and marks the lines a person should check.

| Step | Model | SIE call |
|---|---|---|
| Voice note to text | `openai/whisper-large-v3-turbo` | `extract` |
| Photo to text | `lightonai/LightOnOCR-2-1B` | `extract` |
| Product in each segment | `urchade/gliner_multi-v2.1` | `extract` |
| Catalog candidates | `BAAI/bge-m3` | `encode` |
| Pick the product | `Qwen/Qwen3-Reranker-0.6B` | `score` |

All five are in SIE Serverless and in SIE's model configs.

The text is cut at commas, line breaks, sentence ends and "and" in English,
Hindi and Tamil. A segment with a number but no product tag still counts, and
unit words are read in the three languages (`kilo`, `கிலோ`, `டஜன்` and others).
Quantities are parsed, digits or number words, and each goes to the nearest
product on its side, never across another product. A line goes to review when its score is
below `--min-score`, when it has no quantity, when its unit is unknown (such as
"bags", never read as the catalog's unit), or when its unit is not the one the
catalog sells by. A message that gives no line at all, such as an empty
transcript or a photo with no text, goes to review as a whole rather than
coming back as an empty order. When SIE reports a failed item at any step, the run stops
with exit status 1 and prints the step and its error code: an order with a
step missing is not printed. The catalog,
[data/catalog.csv](data/catalog.csv), has 16 grocery items with a unit, a price
in rupees and local names in romanised Hindi and Tamil. Swap in your own.

## Run it

```sh
uv sync --frozen
SIE_API_KEY=sk-sie-... uv run --frozen python intake.py --samples
```

With `SIE_API_KEY` set and no `SIE_BASE_URL`, the client calls SIE Serverless,
with `SIE_BASE_URL` that server or cluster. `--samples` runs the five messages
in [data/](data/). `--text`, `--voice` and `--photo` take one message. The key is
never printed, and a failure prints only the error type and status, or the
step and error code of a failed item.

### On your own machine

One `sie-server` serves one bundle. LightOnOCR is in the `transformers5` bundle,
served there as `lightonai/LightOnOCR-2-1B:transformers`, and the other four
models are in the default bundle. Start one server of each. Both require the token
created here, which replaces a Serverless key in this terminal:

```sh
export SIE_API_KEY=$(openssl rand -hex 24)
if SIE_AUTH_TOKEN=$SIE_API_KEY docker run -d --name sie-default -p 8080:8080 -e SIE_AUTH_TOKEN \
    -v sie-hf-cache:/app/.cache/huggingface \
    ghcr.io/superlinked/sie-server:latest-cpu-default &&
  SIE_AUTH_TOKEN=$SIE_API_KEY docker run -d --name sie-transformers5 -p 8081:8080 -e SIE_AUTH_TOKEN \
    -v sie-hf-cache:/app/.cache/huggingface \
    ghcr.io/superlinked/sie-server:latest-cpu-transformers5; then
  # Wait up to five minutes for both servers; stop early if a container exits.
  # An answer counts only if both containers are still running after it.
  running() {
    [ "$(docker inspect -f '{{.State.Running}}' sie-default sie-transformers5)" = "$(printf 'true\ntrue')" ]
  }
  ready() {
    curl -sfo /dev/null --max-time 5 localhost:8080/readyz &&
      curl -sfo /dev/null --max-time 5 localhost:8081/readyz && running
  }
  deadline=$(($(date +%s) + 300))
  until ready || [ "$(date +%s)" -ge "$deadline" ] || ! running; do sleep 2; done
  if ready; then
    SIE_BASE_URL=http://localhost:8080 \
      SIE_OCR_BASE_URL=http://localhost:8081 SIE_OCR_API_KEY=$SIE_API_KEY \
      uv run --frozen python intake.py --samples --min-score 0 \
      --ocr-model lightonai/LightOnOCR-2-1B:transformers
  else
    docker logs --tail 50 sie-default; docker logs --tail 50 sie-transformers5
  fi
fi
```

The client sends `SIE_API_KEY` only to `SIE_BASE_URL`, so the OCR server's token goes
in `SIE_OCR_API_KEY`. The servers keep running for further messages, which need the
same variables. `docker rm -f sie-default
sie-transformers5` stops and removes them, which a second `docker run` under
those names needs first.

On a GPU Qwen3 Reranker returns a probability, which the default `--min-score
0.5` is set for. Without a GPU SIE serves it through a fallback whose scores are
not bounded to 0 to 1, hence `--min-score 0`.

### Recorded local run

On 14/12/2026 the samples ran on an Apple Silicon laptop against two CPU servers
from this repository at commit `9d6295195`: `mise run serve -- -b default
--device cpu` and `mise run serve -- -b transformers5 --device cpu`. Whisper
needs `sie-audio-prep`, which `mise run sync` skips, so it was added with `mise
exec -- uv sync --frozen --project . --package sie-audio-prep --inexact`. With
the models loaded the five messages took about 30 seconds.

Every item in the samples matched the right product, quantity and unit:

| Message | Lines | Total, rupees |
|---|---|---|
| Voice note | wheat flour 10 kg, sunflower oil 3 l, moong dal 2 kg | 1,210 |
| Photo | Ponni rice 10 kg, toor dal 2 kg, ghee 1 kg, milk 6 l, salt 2 kg | 1,958 |
| Hindi-English | basmati rice 5 kg, mustard oil 2 l, sugar 1 kg | 1,005 |
| Tamil | toor dal 2 kg, groundnut oil 1 l, eggs 3 dozen | 762 |
| English | tea 0.5 kg, eggs 2 dozen, onions 4 kg | 588 |

Whisper wrote the voice note word for word, and "Also some tomatoes if they are
fresh" went to review with no quantity. An earlier run, when GLiNER was also
asked for quantities, matched the same lines with scores from 3.7 to 9.3. In that
run "2 packet biscuits" and "3 bars of soap", which the catalog does not sell,
scored -4.2 and went to review, but "1 kg chana dal" was matched to toor dal at
3.5 and accepted. A near neighbour can pass the threshold, so keep a person on
orders that matter.

An end-to-end run against SIE Serverless has not been recorded yet.

## Test without a key

```sh
uv run --frozen python -m unittest discover -s tests -v
uv run --frozen ruff check . && uv run --frozen ruff format --check .
```

The tests replace `SIEClient` with a fake that embeds bags of words and reranks
by word overlap. They check parsing, the model and options of each call, unit
conversion, each review reason and the error output. Nothing leaves the machine.

## The sample data

All of it is made up: no real customer, shop or order. The three typed orders in
[data/messages.json](data/messages.json) are in Hindi and English written in
Latin script, in Tamil, and in English. [data/voice-note.wav](data/voice-note.wav)
is 9.6 seconds of English spoken by `hexgrad/Kokoro-82M` (Apache-2.0), voice
`bf_emma`, through SIE's text-to-speech `extract` call on a local server.
[data/handwritten-order.png](data/handwritten-order.png) is a six-line list
drawn with Pillow in a handwriting-style font, each letter nudged and tilted, on
ruled paper. `make_fixtures.py --photo` and `--voice` make them again.
