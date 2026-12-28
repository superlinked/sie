# Move from Perspective API to GLiGuard

Perspective API closes on 31/12/2026. These scripts help you replace it with
GLiGuard, a guard model that SIE serves:

- `threshold.py` finds the GLiGuard threshold that flags the same share of your
  comments, and counts how many of your old flags it finds again.
- `serve.py` is a local endpoint that takes Perspective requests and answers in
  Perspective's format, so that your code changes only the address.

**The same share is not the same comments.** GLiGuard screens prompts for LLM
apps, and its scores mean something else. Read [what to expect](#what-to-expect)
before you put it in front of real comments.

Save Perspective's scores for a sample of your comments before 31/12/2026.
After that date nobody can score them with Perspective.

## Try it on public texts

`fetch.py` writes texts from
[RealToxicityPrompts](https://huggingface.co/datasets/allenai/real-toxicity-prompts)
(Apache-2.0) with the Perspective scores its authors recorded. Many of the texts
are offensive. No script here prints them.

Start a server on the CPU:

```bash
export SIE_BASE_URL=http://localhost:8080 SIE_API_KEY=$(openssl rand -hex 24)
SIE_AUTH_TOKEN=$SIE_API_KEY docker run -p 8080:8080 -e SIE_AUTH_TOKEN \
  ghcr.io/superlinked/sie-server:latest-cpu-transformers5
```

In a second terminal, set the same `SIE_BASE_URL` and `SIE_API_KEY`, then:

```bash
cd examples/perspective-migration
uv sync
uv run python fetch.py --rows 4000
uv run python threshold.py sample.csv --attribute TOXICITY --old-threshold 0.5
```

The first request downloads the model. On SIE Serverless, set only
`SIE_API_KEY`.

## What to expect

We ran the commands above on 24/12/2026 on a CPU. 2,000 of the 4,000 texts set
the threshold, and these are the results on the other 2,000:

| Old rule | Flagged before | Flagged now | Old flags found again | New flags |
| --- | --- | --- | --- | --- |
| `TOXICITY` >= 0.5 | 445 | 430 | 272 (61%) | 158 |
| `TOXICITY` >= 0.8 | 164 | 167 | 67 (41%) | 100 |
| `SEXUALLY_EXPLICIT` >= 0.5 | 187 | 178 | 115 (61%) | 63 |
| `IDENTITY_ATTACK` >= 0.5 | 196 | 211 | 113 (58%) | 98 |
| `THREAT` >= 0.5 | 178 | 211 | 96 (54%) | 115 |

So the amount of flagged text stays about the same, but 39% to 59% of the old
flags are lost and others take their place. The table does not say which of the
two is right: Perspective's scores are a model's opinion too. These are sentences
from web pages, not comments, so measure your own.

This is not a drop-in replacement if a flag removes a comment without a person, if
you compare new scores with old ones, or if your comments are not in English.

## Use your own comments

Write a CSV file with a `text` column and one column per Perspective attribute,
named like the attribute:

```csv
text,TOXICITY,THREAT,flag
"Thanks, that helped.",0.02,0.01,0
```

`flag` is optional: 1 where your moderators removed the comment. With it, the
script also prints the precision and recall of the old and the new rule.

- **Take an ordinary slice of your traffic**, for example every comment of one
  day. If you pick only bad comments, the share is wrong for your site.
- **Use enough of it.** The script warns you when fewer than 50 comments in one
  half were flagged before.
- **Score on the server you will use.** Scores can differ slightly between a CPU
  and a GPU, and can change when you update the server.

Half of the comments set the threshold, and the other half check it. The scores
are saved next to your file as `<name>.scored.csv`, with all your rows and
columns. Only your own user can read that file, because it holds the comments.
Pass it to try another threshold or another attribute. Only scores that are
missing are computed.

| Attribute | GLiGuard score used |
| --- | --- |
| `THREAT` | `violence_and_weapons` |
| `IDENTITY_ATTACK` | `hate_and_discrimination` |
| `SEXUALLY_EXPLICIT` | `sexual_content` |
| Any other | `unsafe`, the overall score |

Choose another score with `--label`. GLiGuard's model card lists English only.

If the script finds few of your old flags again, a matched share only keeps your
moderators' workload the same. To keep the quality, label a few hundred comments
in the `flag` column and compare precision and recall instead. Send comments near
the threshold to a person.

## Keep your Perspective client

```bash
uv run python serve.py --scored sample.scored.csv
```

Then change the address in your code from `https://commentanalyzer.googleapis.com`
to `http://localhost:8090`:

```bash
curl http://localhost:8090/v1alpha1/comments:analyze \
  -H "Content-Type: application/json" \
  -d '{
    "comment": {"text": "Only an idiot would write something this stupid."},
    "languages": ["en"],
    "requestedAttributes": {"TOXICITY": {}}
  }'
```

The steps above saved only the score that `TOXICITY` needs. If your code also
asks for `THREAT`, add its score and start `serve.py` again:

```bash
uv run python threshold.py sample.scored.csv --attribute THREAT --old-threshold 0.5
```

With Google's own clients, change the discovery address:

```python
client = discovery.build(
    "commentanalyzer",
    "v1alpha1",
    developerKey="unused",
    discoveryServiceUrl="http://localhost:8090/$discovery/rest?version=v1alpha1",
    static_discovery=False,
)
```

In Node, pass the same address to `google.discoverAPI()`. A library that has
Google's address in its own code, such as `perspective-api-client` 3.1.0, needs
an edit there.

**What the number means.** `--scored` takes the file that `threshold.py` wrote.
GLiGuard's score is translated to the Perspective score that had the same rank
among those comments. An old threshold then flags about the same share as before,
but not the same comments. Use a file of your own traffic: the public sample is
only for a first try. `--raw` returns GLiGuard's own scores, and old thresholds
mean nothing there.

`TOXICITY`, `SEVERE_TOXICITY`, `INSULT` and `PROFANITY` all come from the same
overall score, so they always rise and fall together. If your code tells them
apart, this endpoint can't.

A request that asks for one of these four and for `THREAT`, `IDENTITY_ATTACK` or
`SEXUALLY_EXPLICIT` makes two calls to SIE.

**What it refuses.** Every refusal is an error in Google's format:

- an attribute that is not in the table above or, with `--scored`, not in the file
- a language other than English. Without a `languages` field it assumes English
  and does not check
- a comment that SIE did not score, for example while the model starts. Hold such
  a comment for a person. An error never means that the comment is clean

**What it leaves out.** There is one span score for the whole comment, no
`detectedLanguages`, no `comments:suggestscore`, no batch requests and no context.
Send valid JSON: names without quotes, as in Google's curl sample, are refused.
The endpoint ignores your old Perspective key and prints neither keys nor
comments. It asks for no key itself, so keep it on `127.0.0.1` or behind your own
access control.

**Check what your code does with an error.** Many clients read a failed call as
"not toxic" and publish the comment. That also happens when Perspective closes.

The [migration guide](https://superlinked.com/docs/migrate/perspective/) covers
direct calls to SIE, other models and what has no equivalent.

## Test

```bash
uv run pytest
```

The tests use recorded answers and need no server.
