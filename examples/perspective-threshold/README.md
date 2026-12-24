# Find a GLiGuard threshold from your old Perspective scores

Perspective API closes on 31/12/2026. This script takes comments that you
scored with Perspective and proposes a threshold for GLiGuard, a guard model
that SIE serves, that flags the same share of them.

**The same share is not the same comments.** GLiGuard screens prompts for LLM
apps. It has no label for toxicity, insults or profanity, so it often flags
other comments than Perspective did. The script counts how many of your old
flags are flagged again. Read that number before the threshold.

Save Perspective's scores for a sample of your comments before 31/12/2026.
After that date nobody can score them with Perspective.

## Try it on public texts

`fetch.py` writes 1,000 texts from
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
cd examples/perspective-threshold
uv sync
uv run python fetch.py --rows 1000
uv run python threshold.py sample.csv --attribute TOXICITY --old-threshold 0.5
```

The first request downloads the model. Our run on a laptop CPU printed this:

```text
GLiGuard has no label for TOXICITY. This uses its overall unsafe score, a different question.
Flag a comment when GLiGuard's unsafe score is at least 0.9919661283493042

Checked on the other 500 comments:
  TOXICITY >= 0.5 flagged 111 (22.2%)
  the new threshold flags 123 (24.6%)
  76 of the 111 old flags are flagged again
  47 comments are flagged that were not before
```

The share matches, but a third of the old flags are gone and 47 others took
their place. At `--old-threshold 0.8` it is worse: 13 of 39 old flags are
flagged again. These texts are sentence halves from web pages, so expect other
numbers on your comments.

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
are saved next to your file as `<name>.scored.csv`. Pass that file to try another
threshold without scoring again.

| Attribute | GLiGuard score used |
| --- | --- |
| `THREAT` | `violence_and_weapons` |
| `IDENTITY_ATTACK` | `hate_and_discrimination` |
| `SEXUALLY_EXPLICIT` | `sexual_content` |
| Any other | `unsafe`, the overall score |

Choose another score with `--label`. GLiGuard's model card lists English only.

## Which rule to pick

If the script finds few of your old flags again, a matched share only keeps your
moderators' workload the same. To keep the quality, label a few hundred comments
in the `flag` column and compare precision and recall instead. Send comments near
the threshold to a person.

The [migration guide](https://superlinked.com/docs/migrate/perspective/) covers
the API calls and what has no equivalent.

## Test

```bash
uv run pytest
```

The tests need no server and no network.
