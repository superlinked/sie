# Tune a classifier on your labels and serve it

You have examples that people labelled, and a yes-or-no question to ask about
new text. This example fine-tunes a small encoder on the labels, compares it
with TF-IDF on rows neither has seen, and serves it on `/v1/decisions`.

The comparison comes first for a reason. TF-IDF trains in seconds on a CPU. If
it is as good on your data, keep it. The report lists every comparison that the
fine-tuned model does not win.

The sample task is to find unfair terms in online Terms of Service.

| | |
|---|---|
| Data | UNFAIR-ToS from [LexGLUE](https://huggingface.co/datasets/coastalcph/lex_glue), CC BY 4.0: 9,350 sentences labelled by lawyers |
| Base model | [ModernBERT-large](https://huggingface.co/answerdotai/ModernBERT-large), Apache 2.0, 396M parameters |
| Baseline | Word and character TF-IDF with logistic regression |
| SIE adapter | `sequence_classification`, in the server's default bundle from 0.13.0 |

## Run it

Training needs a GPU. This ran on one NVIDIA L4 (24 GB).

```sh
uv sync --frozen
uv run --frozen selfcheck.py    # the code's own checks, no download, no GPU
uv run --frozen make_data.py    # writes data/{train,validation,test}.jsonl
uv run --frozen recipe.py       # trains both, prints the report, writes runs/<time>/
```

A run folder holds the checkpoint (`model/`), the SIE model config that serves
it (`server.yaml`) and every number (`report.json`).

## Results

One run on every training row, seed 13, on an L4. The test set has 1,607
sentences, 172 of them unfair. Each threshold is the lowest score that reaches
95% precision on the validation rows.

| | Average precision | Precision | Recall | Training |
|---|---:|---:|---:|---:|
| TF-IDF | 0.874 | 0.958 | 0.529 | 6 s |
| Fine-tuned | 0.910 | 0.971 | 0.593 | 305 s |

The 95% interval of the average-precision difference is -0.005 to +0.077, so
this run alone does not settle it. In the same run TF-IDF flags more of the
`limitation of liability` (21 against 19 of 38) and `unilateral change` (23
against 19 of 38) sentences, and 23 sentences are decided correctly by TF-IDF
alone, against 35 the other way round.

### Fewer labels, and other seeds

Average precision with random subsets of the training rows. The seed picks the
subset and the order of training.

| Training rows | TF-IDF, seeds 13 / 14 / 15 | Fine-tuned, seeds 13 / 14 / 15 |
|---:|---|---|
| 250 | 0.608 / 0.607 / 0.605 | 0.628 / 0.446 / 0.571 |
| 500 | 0.734 / 0.717 / 0.709 | 0.683 / 0.683 / 0.779 |
| 1,000 | 0.796 / 0.794 / 0.804 | 0.338 / 0.851 / 0.871 |
| 2,000 | 0.849 / 0.848 / 0.833 | 0.877 / 0.897 / 0.884 |
| 5,477 | 0.874 / 0.874 / 0.874 | 0.910 / 0.907 / 0.912 |

From 2,000 rows the fine-tuned model is ahead on every seed. Up to 500 it
usually loses, and at 1,000 one of three runs failed to learn the task. With
few labels, keep TF-IDF, or train several seeds and choose on the validation
rows. About one row in nine is unfair, so 1,000 rows hold about 120 unfair ones.

The thresholds do not hold exactly on new rows: two of the three full runs
reach 0.927 and 0.948 precision on the test set, below the 0.95 they were set
for.

## Serve it

Start a server with the run's config and checkpoint mounted. SIE reads the class
names from the checkpoint, and does not load it when the config names other ones.

```sh
RUN=$(ls -d runs/* | tail -1)
export SIE_API_KEY=$(openssl rand -hex 24)
docker run -d --name tuned-classifier --gpus all -p 127.0.0.1:8080:8080 \
  -e SIE_AUTH_TOKEN=$SIE_API_KEY \
  -v "$PWD/$RUN/server.yaml:/app/models/my-team__unfair-clause.yaml:ro" \
  -v "$PWD/$RUN/model:/weights:ro" \
  ghcr.io/superlinked/sie-server:v0.13.0-cuda12-default
uv run --frozen serve.py "$RUN"
```

Without a GPU, use `v0.13.0-cpu-default` and leave out `--gpus all`. Add
`--platform linux/amd64` on an Arm machine.

`serve.py` waits for the model to load, sends the test rows, and compares the
answers with the training run's. With server 0.13.0 run from source on the L4,
the first answer came after 24 seconds, average precision was 0.9101 against
0.9102 in training, and no row was decided differently at the threshold. One
decision at a time took 27 ms at the median.

A caller asks for one class by its name:

```python
import os

from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key=os.environ["SIE_API_KEY"])
decision = client.decisions.create(
    model="my-team/unfair-clause",
    input="We may suspend or close your account at any time, for any reason and without notice.",
    questions=[{"type": "predicate", "name": "unfair"}],
)
print(decision.answers[0].probability)
```

The server returns a probability. Compare it with `test.fine-tuned.threshold` in
the run's `report.json`, which is the score that reached the precision you asked
for on the validation rows.

## Use your own labels

1. Write `train.jsonl`, `validation.jsonl` and `test.jsonl`, one object per line:
   `{"text": "...", "label": "unfair"}`. Keep near-copies of a text in one split;
   the recipe refuses a text that is in two. An optional `types` list breaks the
   report down by kind.
2. Set the class names, the positive class, the precision you need and the
   served model's id in [rules.yaml](rules.yaml).
3. Run `uv run --frozen recipe.py --data <folder>`. It stops if a text is longer
   than `model.max_length` tokens, because SIE refuses such a text and does not
   cut it. The model reads up to 8,192 tokens, so raise the limit if you need to.

To make a new version, train again and give it a new `served_model` id. The old
one keeps serving until you move your callers.

## What this does not show

- One data set with one kind of text. Your labels decide which side wins.
- Several classes at once. The recipe trains one yes-or-no question.
- A comparison with a zero-shot model or an LLM. If you have no labels yet,
  start with one of those: [typed decisions](../typed-decisions) asks questions
  of models that need no training.

UNFAIR-ToS: Lippi et al., 2019, in LexGLUE: Chalkidis et al., 2022, CC BY 4.0.
`make_data.py` changes it: a sentence with any unfair term becomes `unfair`, and
a sentence repeated in two splits is dropped from the earlier one.
