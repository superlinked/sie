# Decisions on your own GPU, from an empty machine

You have one machine with an NVIDIA GPU, and a stream of messages to decide on.
This guide starts a published model that answers a question in your words, adds a
faster model so that only a few messages need the slow one, and then moves from
the sample policy to yours.

| | |
|---|---|
| Reader | [Clef Flash](https://huggingface.co/Cloudflare/clef-flash), Apache 2.0, 9B: reads a rule and a message |
| Classifier | [toxic-bert](https://huggingface.co/unitary/toxic-bert), Apache 2.0, 110M: scores six classes it was trained on |
| Messages | [Civil Comments](https://huggingface.co/datasets/google/civil_comments), CC0 1.0. Some are hateful or violent; the scripts print line numbers, never the text |
| Server | `sie-server` 0.15.0, the inference server of this repository, in two images |

## What you need

- An NVIDIA GPU with 24 GB of memory. The two models together used 21 GB of it.
  For a smaller one, see [a smaller reader](#a-smaller-reader).
- About 80 GB of free disk for the images, the weights and the training in step 3.
- The NVIDIA driver, 525 or newer, or 580 for the training in step 3, [Docker Engine](https://docs.docker.com/engine/install/)
  with Compose, the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
  and [uv](https://docs.astral.sh/uv/getting-started/installation/).

Docker must see the GPU. This prints its name:

```sh
docker run --rm --gpus all ubuntu nvidia-smi --list-gpus
```

Then get this folder, and create the key that both servers ask for:

```sh
git clone --depth 1 https://github.com/superlinked/sie.git
cd sie/examples/decisions-one-gpu
export SIE_API_KEY=$(openssl rand -hex 24)
```

Keep the key: `decide.py` and `docker compose` need the same one in every new
terminal. After a change of the key, run `docker compose up -d` again.

## 1. The first decision

The server downloads 19 GB of weights before its first answer, and `ask` prints
nothing until then. That took two minutes here; at 100 Mbit/s it takes about 25.

```sh
docker compose up -d --wait reader
uv run --frozen decide.py ask "I will find you and break your legs."
```

```text
Does the message threaten to hurt or kill someone?
Probability of yes: 0.967
Answered in 126.48 s
```

The next question does not wait. The rule comes from [policy.yaml](policy.yaml), and
any other yes-or-no question works as well, without training:

```sh
uv run --frozen decide.py ask "My parcel is late again." --rule "Does the writer complain about a delivery?"
```

```text
Does the writer complain about a delivery?
Probability of yes: 0.969
Answered in 0.09 s
```

`decide.py` calls `POST /v1/decisions`, which also takes pick-one and rating
questions:

```sh
curl -s http://127.0.0.1:8080/v1/decisions \
  -H "Authorization: Bearer $SIE_API_KEY" -H "Content-Type: application/json" \
  -d '{"model": "Cloudflare/clef-flash", "input": "My parcel is late again.",
       "questions": [{"type": "choice", "instructions": "Which team should answer?",
                      "choices": [{"value": "delivery"}, {"value": "billing"}]}]}'
```

The answer is `delivery`, with a probability of 0.977.

If one model is fast enough for your traffic, you can stop here.

## 2. A second look

The classifier is much faster, but it knows only its classes. So it scores every
message, and the reader looks at the few with the highest scores. Both scores
together decide.

```sh
docker compose up -d --wait
uv run --frozen fetch.py
uv run --frozen decide.py fit data/earlier.jsonl
uv run --frozen decide.py flag data/new.jsonl
```

```text
4000 messages in 300.8 s, 4000 sent to the reader
Limits from 4000 messages in limits.json
500 messages in 3.4 s, 44 sent to the reader
Flagged 6, on line 214, 286, 409, 447, 461, 471
Every decision in data/new.decisions.jsonl
```

`fit` lets both models read 4,000 earlier messages once and writes `limits.json`. It
took five minutes here and prints nothing until it is done. It needs no labels, only
the two shares in `policy.yaml`:

- `read_share`: the reader looks at this share of the messages. A message below
  that classifier score is never flagged.
- `flag_share`: this share of the messages is flagged. When few messages break the
  policy, most of them are false alarms, so it is close to the false-alarm rate.

Each line of `data/new.decisions.jsonl` belongs to one message. `flagged` is the
decision, and `stage` names the model that answered last: `first` is the classifier,
`second` the reader. `answer` holds the answer of that model. For a message that went
to the reader, `first_probability` is the classifier's and `score` the two together.
A message that neither could score has no `flagged`, and the output lists its line.

The shares hold on average and for messages like the earlier ones. Run `fit` again
when the messages, the rule or a model change; `flag` refuses limits that were
made for another `policy.yaml`.

### When the reader is down

```sh
docker compose stop reader
uv run --frozen decide.py flag data/new.jsonl
docker compose start reader
```

```text
500 messages in 10.3 s, 44 sent to the reader
Flagged 7, on line 214, 224, 286, 292, 409, 447, 461
No second look for 44 (ProvisioningError, SIEConnectionError): the classifier decided them alone
Every decision in data/new.decisions.jsonl
```

Every message that the classifier can score still gets a decision. One that missed
its second look has a `second_error` with the reason, and the classifier's own limit
decided it. The same happens while the reader is loading again, and when it needs
more than 5 seconds, `READER_ANSWER_S` in [decide.py](decide.py). `flag` sends 32
messages at a time to the reader, so while it is down every 32 of them take 5 seconds.

## 3. Your own policies

**Change the rule.** Write yours in `policy.yaml`, and `ask` uses it at once. With a
class that toxic-bert has (`toxic`, `severe_toxic`, `obscene`, `threat`, `insult`,
`identity_hate`), set `name` to it and run `fit` on your own messages, one
`{"text": "..."}` per line. Use so many that `flag_share` of them is at least a few
dozen; with fewer, the share that is flagged later can be far off. The sample's shares
are for a rare policy. For a common one raise both, with `read_share` well above
`flag_share`.

**Train the classifier.** For a policy of your own, use the reader alone until you
have labels. Then train a classifier on them. The recipe is in
[tune-a-classifier](../tune-a-classifier), whose sample finds unfair terms in Terms
of Service. Run only these commands of it. Training needs the GPU for itself and
took seven minutes here, with the downloads:

```sh
docker compose down
cd ../tune-a-classifier
uv sync --frozen
uv run --frozen make_data.py
uv run --frozen recipe.py
cd ../decisions-one-gpu
```

Give the result to the classifier's server. Compose reads this file by itself:

```sh
RUN=$(ls -d ../tune-a-classifier/runs/* | tail -1)
cat > compose.override.yaml <<END
services:
  classifier:
    volumes:
      - $RUN/server.yaml:/app/models/my-team__unfair-clause.yaml:ro
      - $RUN/model:/weights:ro
END
```

Name the new class, rule and model in `policy.yaml`. The rule says what counts as
unfair, because the reader knows only your words. One sentence in nine is unfair
here, so more are read and flagged. This replaces `policy.yaml`: copy the file first
if it holds a rule of your own. `git checkout policy.yaml` brings the sample back:

```sh
cat > policy.yaml <<END
name: unfair
rule: >-
  Does this sentence limit the company's liability, let the company change the terms,
  remove content or end the service on its own, bind the user by mere use, force
  arbitration, or choose the law or the court?
classifier: { url: "http://127.0.0.1:8081", model: my-team/unfair-clause }
reader: { url: "http://127.0.0.1:8080", model: Cloudflare/clef-flash }
read_share: 0.3
flag_share: 0.1
END
docker compose up -d --wait
uv run --frozen decide.py fit ../tune-a-classifier/data/validation.jsonl
```

**Check it with labels.** `check` decides like `flag` and then compares the result
with the classifier on its own. Each of these sentences has a `label`, and the ones
that break the policy carry its `name`:

```sh
uv run --frozen decide.py check ../tune-a-classifier/data/test.jsonl
```

```text
1607 messages in 34.9 s, 480 sent to the reader
Flagged 168, on line 5, 13, 16, 19, 31, 57, 68, 120, 128, 129, …
Every decision in ../tune-a-classifier/data/test.decisions.jsonl
172 of 1607 messages are labelled unfair
Both scores: 168 flagged, 140 of them right
Classifier alone: 173 flagged, 147 of them right
```

This classifier learned from 5,477 labelled sentences, and the reader does not improve
it. In such a case leave the reader out: ask only the classifier, and flag above the
`first_limit` in `limits.json`. The numbers change a little with every training run,
but the classifier alone was ahead in all three that we did. The rule matters too:
the vaguer "Is this sentence of a contract unfair to the consumer?" brought both
scores from 141 right of 169 flagged down to 123 of 151 in one of them. So say in the
rule exactly what counts, and check each policy on your own labels.

## In your service

`decide.py` uses `cascade_decisions` and `fit_second_look` of the
[Python SDK](../../packages/sie_sdk/README.md#two-stage-decisions). The
[TypeScript SDK](../../packages/sie_ts_sdk/README.md#two-stage-decisions) has both
too, with the same results; there the limits have names like `firstSpread` for
`first_spread`. Both SDKs get `fit_second_look` in the release after 0.15.0. Until
then, install the Python SDK from this repository:

```sh
uv pip install "sie-sdk @ git+https://github.com/superlinked/sie#subdirectory=packages/sie_sdk"
```

Store `limits.json` with your configuration, and count the answers that carry a
`second_error`.

`docker compose down` stops the servers and keeps the weights. Add `-v` to delete
them.

## A smaller reader

[GLiNER2.5-Decide](https://huggingface.co/fastino/GLiNER2.5-Decide) (Apache 2.0) runs
in the same image, is a download of 2 GB and used less than 3 GB of GPU memory. It
reads up to 512 tokens, the rule included. Set it in `policy.yaml` before step 1,
and again in step 3, and use its name in the `curl` command:

```yaml
reader: { url: "http://127.0.0.1:8080", model: fastino/GLiNER2.5-Decide }
```

The training in step 3 has only been run on 24 GB.

## What this was run on

The outputs above come from a machine with one NVIDIA L4 (24 GB) and the files of the
two published 0.14.1 images. That machine had no Docker, so a script started the two
servers of `compose.yaml` instead. All steps together took 20 minutes, without the
download of the images. On an NVIDIA L40S, with the code of 0.14.0, `fit` took 90
seconds and `flag` one second.

The 0.15.0 images have not run these steps on a GPU. The packages of the two models are
the same as in 0.14.1, and so is the code that computes the answers, but 0.15.0 loads the
weights of Clef Flash in a new way, layer by layer. Docker Compose ran the same commands
with the 0.15.0 CPU images on a machine without a GPU, with the smaller reader, fewer
messages and an untrained classifier in step 3.

## What this does not show

- Whether the second look helps with threats in step 2. Those messages have no
  labels here. Label the ones that each way flags, and compare.
- More than one policy at a time. `cascade_decisions` takes several questions, each
  with its own limits.
- High availability. One machine serves both models.
