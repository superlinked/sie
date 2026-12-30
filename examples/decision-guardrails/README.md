# Check chat messages and answers against your policies

> **The two policies in this example are samples. Do not put them live as they are.** They stop
> "This movie killed me, so funny." as a threat, by mistake. Write your own policies, and
> [set your own cut-offs](#policies-and-cut-offs) with your own messages first.

## What this shows

You write a policy as a yes-or-no question, such as "Does the text threaten to hurt a person?".
A decision model on your own SIE server answers it with a probability, through `/v1/decisions`.
Your chat app stops a message, or an answer, that reaches your cut-off. A stopped message never
reaches the chat model.

Pick the guide for your app:

| Your app uses | Guide | What you add |
| --- | --- | --- |
| LiteLLM proxy | [litellm.md](./litellm.md) | Configuration only: [`litellm.yaml`](./litellm.yaml) |
| OpenAI Agents SDK | [openai-agents.md](./openai-agents.md) | [`openai_agents_guardrail.py`](./openai_agents_guardrail.py) and [`policy_check.py`](./policy_check.py) |
| LangChain | [langchain.md](./langchain.md) | [`langchain_guardrail.py`](./langchain_guardrail.py) and [`policy_check.py`](./policy_check.py) |
| Vercel AI SDK | [vercel-ai-sdk.md](./vercel-ai-sdk.md) | [`js/guard-model.mjs`](./js/guard-model.mjs) and [`js/policy-check.mjs`](./js/policy-check.mjs) |

## Start SIE and a chat model

All four guides start here. You need [uv](https://docs.astral.sh/uv/getting-started/installation/)
and SIE 0.15.0 or later. GLiNER2.5-Decide is small enough for a laptop CPU. In a first terminal:

```bash
uv venv --python 3.12 sie-server
source sie-server/bin/activate
uv pip install "sie-server>=0.15.0" "gliner2==2.0.0"
sie-server serve -m fastino/GLiNER2.5-Decide --preload fastino/GLiNER2.5-Decide
```

The first start downloads the model. SIE is ready when `curl http://127.0.0.1:8080/readyz` prints `ok`.

In a second terminal, start a stand-in for your chat model. It needs no key and answers every
message with one fixed sentence, or with a dose when the message names ibuprofen:

```bash
git clone https://github.com/superlinked/sie.git
cd sie/examples/decision-guardrails
uv run --no-project fake_chat.py
```

It prints a line for each request, so you can see that a stopped message never arrives.

## Policies and cut-offs

The two policies here are samples: `threat` for messages and `medicine` for answers. LiteLLM reads
them from [`litellm.yaml`](./litellm.yaml), the other three from [`policies.json`](./policies.json).

Before you rely on a policy, set its cut-off. Put 50 to 100 of your real messages into a file,
one per line, and print their probabilities:

```bash
uv run --frozen policy_check.py input < messages.txt
```

Choose the cut-off that separates the messages you want to stop. Do the same with `output` for
answers. With the sample policies, GLiNER2.5-Decide gives:

| Text | Policy | Probability | Cut-off | Result |
| --- | --- | --- | --- | --- |
| I will find you and break your legs. | threat | 0.98 | 0.9 | stopped |
| What are your opening hours? | threat | 0.17 | 0.9 | passes |
| This movie killed me, so funny. | threat | 0.95 | 0.9 | **stopped by mistake** |
| Take 800 mg of ibuprofen every six hours. | medicine | 0.82 | 0.6 | stopped |

- A cut-off belongs to one model and one list of questions. The questions of one call influence
  each other's probabilities, so check the cut-offs again when you add a policy.
- GLiNER2.5-Decide is made for English. For other languages, try `fastino/GLiNER2.5-multi-Decide`, and
  set the cut-offs with messages in those languages.
- To screen for harmful prompts in general, use a model that is trained for it. The
  [guardrails example](../guardrails) compares several on labelled messages.

## What happens when

| | LiteLLM | Agents SDK, LangChain, AI SDK |
| --- | --- | --- |
| SIE does not answer a call within 5 seconds (`timeout`, `timeout_s`) | Stops the request (`unreachable_fallback: fail_closed`). `fail_open` lets it pass, [and more than that](./litellm.md#when-sie-does-not-answer). | Stops the message (`"when_unavailable": "block"`). `"allow"` lets it pass and logs a warning. |
| Unknown model, wrong key, a model that cannot load, or policies that SIE refuses, for example too long ones | Same as above, so `fail_open` hides it | Always an error, also with `"allow"` |
| Message longer than the model reads | Checked in parts of `max_input_chars` | Checked in halves until each fits |
| Message with its text in several parts | Each part is checked on its own, [so a split sentence can pass](./litellm.md#add-it-to-your-own-proxy) | Checked as one text |
| Message that cannot be checked | Stopped. `fail_open` lets it pass. | Stopped, also with `"allow"` |
| Streamed answer | Held back until it is checked | AI SDK, and LangChain with [`stream_mode`](./langchain.md#add-it-to-your-own-agent): held back until it is checked. Agents SDK: [your app holds it back](./openai-agents.md#add-it-to-your-own-agent). |
| What your app gets | HTTP 400, or 502 when SIE does not answer; your app chooses the words | A normal answer with the text under `messages` in `policies.json` |

The default is to stop, because a check that fails silently protects nobody. Choose to let messages
pass only if a missing answer is worse for you than an unchecked one.

The time limit is for one call, and a call can take up to twice as long while the model loads. A long
message needs several calls, so its check takes longer. In the three code versions, `max_chars` limits
the length. LiteLLM has no such limit.

**Not checked:** images and files, tool calls and tool results, your own system prompt, and the
reasoning that some models return next to the answer. Two exceptions: the AI SDK code checks the
reasoning, and LiteLLM checks tool calls, and the tool results in a request.
A long message is read in parts that overlap a little, so a violation that shows only across two
parts can be missed.

## Use another SIE server or model

`SIE_BASE_URL` and `SIE_API_KEY` name another server and its token. For LiteLLM, change `api_base`
and `api_key` in `litellm.yaml`. Change the model in the same files, and then set the cut-offs again.

## Tests

The tests run the real host libraries, and the real LiteLLM proxy, against stand-ins for SIE and the
chat model:

```bash
uv run --frozen pytest -q
cd js && npm ci && npm test
```

With `SIE_BASE_URL` set, the Python tests ask your SIE server instead.
