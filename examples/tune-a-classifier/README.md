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
If you also have many texts without a label, see the
[next section](#few-labels-and-many-texts-without-one).

The thresholds do not hold exactly on new rows: two of the three full runs
reach 0.927 and 0.948 precision on the test set, below the 0.95 they were set
for.

## Few labels, and many texts without one

Let [Clef Flash](https://huggingface.co/Cloudflare/clef-flash) answer your question
about the texts that nobody labelled, and train on its answers together with your
labels. Clef Flash is a 9B decision model that reads a question in your words. The
classifier that learns from it is much smaller and is served as below.

On two data sets this gave a better model than the same labels alone. How much it is
worth depends on your data. On the sample it was about as good as 500 more labels, see
[What it brought](#what-it-brought). **It brings nothing for a rule that Clef Flash
itself gets wrong.** Step 2 checks that on your own labels, before you pay for the rest.

You need SIE server 0.14.0 or newer, a GPU with 24 GB, and 60 GB of free disk. Clef
Flash and the training use the GPU one after the other.

### 1. Your rows

Put your three files into `data/`, or pass another folder with `--data` to `recipe.py`
and `ask_clef.py`. Set your class names in [rules.yaml](rules.yaml) as described in [Use
your own labels](#use-your-own-labels). In `train.jsonl`, leave out the `label` of every
text that nobody labelled. `validation.jsonl` and `test.jsonl` need a person's label on
every row, because the threshold and the scores rest on them. The scripts drop a text
without a label that is also elsewhere, and refuse a labelled text that is in two
splits. Look for near-copies yourself: a training text that is almost a test text makes
the scores too good.

To try it on the sample, keep 500 training labels and hide the other 4,977. That is not
500 labels in all: the sample also has 2,266 labelled validation rows and 1,607 test
rows. With only 500 of the validation rows, the check in step 2 said the same, and
TF-IDF changed by at most 0.01. We measured nothing with fewer than 500 labels for the
training and 500 for the validation.

```sh
uv run --frozen make_data.py --labels 500
uv run --frozen recipe.py
```

`recipe.py` leaves out the rows without a label and says how many. Its report is what
your labels give alone, to compare with later.

### 2. Check that Clef Flash knows your rule

Write your question into `teacher.question` in [rules.yaml](rules.yaml), so that yes
means the positive class. The one for the sample is there. Then start Clef Flash and ask
it about the texts that people labelled:

```sh
export SIE_API_KEY=$(openssl rand -hex 24)
docker run -d --name clef-flash --gpus all -p 127.0.0.1:8080:8080 \
  -e SIE_AUTH_TOKEN=$SIE_API_KEY \
  -v clef-weights:/app/.cache/huggingface \
  ghcr.io/superlinked/sie-server:v0.15.0-cuda12-transformers5
uv run --frozen ask_clef.py check
```

```text
Cloudflare/clef-flash on 2266 validation rows, 230 unfair. A probability of
at least 0.622 counts as unfair: that fits your 500 training labels best.

  right when it says unfair: 181 of 306, 59%
  finds: 181 of 230, 79%
  average precision: 0.711, against 0.649 of TF-IDF trained on your labels
```

- **Go on** when its average precision is above that of TF-IDF, which learned from your
  labels alone, and at least about 20% of its yes answers are right.
- **Stop** when only about 5% are right. More texts do not repair that. This rests on
  six rules that we tried on comments, four of them with TF-IDF only: the one with 5%
  gained nothing, and the five others, with 22% to 67%, gained. Between 5% and 22% we
  have no data. The average precision alone does not tell: Clef Flash was above TF-IDF
  on all six.
- **Reword the question** and check again, before you give up. Say exactly what counts.
  A new question asks about every text again. You choose the wording on the validation
  rows, so its check gets a little too good; the test rows stay out of it. A check costs
  only minutes: about 15 short texts a second on an L4, after the first start. That took
  two and a half minutes on a fast connection, because it downloads 19 GB of weights. At
  100 Mbit/s the weights alone take about 25 minutes.
- The numbers move a little. The lowest probability that counts as unfair, the cut, was
  0.643 instead of 0.622 in a second run of the sample, with 177 of 289 right. The
  probabilities differ in their last digits from run to run, and both cuts fit the 500
  labels almost equally well.
- With few positive rows the check is rough. With 500 validation rows, 41 to 51 of them
  unfair, the average precision moved between 0.64 and 0.72.

### 3. Let it answer for the rest, and train

```sh
uv run --frozen ask_clef.py label
docker rm -f clef-flash    # the training needs the GPU for itself
uv run --frozen recipe.py --data data-answered
```

`ask_clef.py label` writes `data-answered/`, or `mine-answered/` with `--data mine`:
your labels as they were, and every other text with a `probability`. It first shifts
Clef Flash's probabilities so that the cut from `check`, 0.622 above, becomes 0.5. It
keeps one copy of a repeated text, and leaves out a text that has a label, is in another
split, or is too long for the classifier. A stopped run goes on where it was.

The fine-tuning learns the probability itself. With `--yes-or-no`, the rows get a
`label` instead, and the report counts them as labels; that brought less in our test.
TF-IDF learns from the answers too, as yes or no, so the report compares both models on
the same rows. Rows that you or another model gave a `probability` work the same way,
next to at least one label of each class.

**Time and price.** On an L4, the sample's 7,632 texts and one training took 17 minutes:
two and a half to download Clef Flash's weights and load them, nine for the answers and
five for the training. We ran the server from the source of 0.14.0, so add the download
of the image, 9.4 GB. For 20,000 texts of this length, about 40 tokens, we calculate 45
minutes. At 0.74 USD an hour, Modal's list price for an L4 on 25 December 2026, that is
0.56 USD for the GPU, for each question. Longer texts take longer. For another card,
take the texts a second that `check` prints, the time of your first training, and the
card's hourly price.

Clef Flash is published under the [Apache License
2.0](https://huggingface.co/Cloudflare/clef-flash/blob/22b75507981345858dd152fbd9a6f8c0c4068b0a/LICENSE);
read it for your own use, and the provider's terms too if you ask a hosted copy instead
of your own server.

### What it brought

Two data sets, one run for each seed or draw. Both are public, and we do not know
whether Clef Flash saw them in its own training.

**The sample.** Average precision on the test rows. The seed picks the 500 training rows
that keep their label (`make_data.py --labels 500 --seed 14`) and the order of training
(`recipe.py --seed 14`). Clef Flash, served by 0.14.0, answered for about 4,880 others.

| Trained on | Seed 13 | Seed 14 | Seed 15 |
|---|---:|---:|---:|
| 500 labels, TF-IDF | 0.734 | 0.717 | 0.709 |
| 500 labels, fine-tuned | 0.683 | 0.680 | 0.779 |
| 500 labels and the answers, TF-IDF | 0.756 | 0.767 | 0.759 |
| 500 labels and the answers, fine-tuned | **0.839** | **0.857** | **0.823** |
| all 5,477 labels, fine-tuned | 0.910 | 0.907 | 0.912 |

- **More labels do the same.** 1,000 training labels alone gave 0.338, 0.851 and 0.871,
  and 2,000 gave 0.877, 0.897 and 0.884 ([table](#fewer-labels-and-other-seeds)). So the
  answers were worth about 500 more labels, and no run failed.
- **Almost nothing at a strict threshold, on two of three seeds.** At the one for 95%
  precision, the fine-tuned model with the answers finds 0.203, 0.145 and 0.250 of the
  unfair sentences, with 1.000, 1.000 and 0.977 precision. The better model on 500
  labels finds 0.198, 0.134 and 0.099, with 1.000, 0.958 and 1.000. The one on all
  labels finds 0.593 with seed 13.
- **A second run** of seed 13, from an empty machine, gave 0.837, and 0.198 at the
  strict threshold with 0.971 precision.
- **The question was not new to the test rows.** It names the kinds of terms that the
  lawyers marked. We had compared it with a vaguer one on the test rows before, and it
  was much better there.
- **Clef Flash itself** has 0.711 on the validation rows. We did not ask it about the
  test rows here.
- **A fine-tuning on 500 labels is not stable.** Seed 14 gave 0.683 in the table further
  up and 0.680 here, from the same rows. A loss that only rounds differently took seed
  13 from 0.683 to 0.354. So `recipe.py` keeps the loss of the first tables for rows
  with labels alone, and uses the one that can learn a probability only when there is
  one.

**Comments.** The training code of this example, driven by a script that is not part of
it, on 60,000 public comments of [Civil
Comments](https://huggingface.co/datasets/google/civil_comments) (CC0): 1,500 with a
label for the training, 500 with a label for the threshold, 20,000 with an answer of
Clef Flash, and 38,000 to judge by the data set's own labels. That script asked six
questions in one request, where `ask_clef.py` asks one, and `model.max_length` was
1,024. Average precision, mean of three random draws:

| Rule | Labels, TF-IDF | Labels, fine-tuned | and yes or no | and the probability | Clef Flash itself |
|---|---:|---:|---:|---:|---:|
| toxicity, 8 in 100 | 0.334 | 0.546 | 0.647 | **0.695** | 0.672 |
| insult, 6 in 100 | 0.339 | 0.555 | 0.658 | **0.716** | 0.700 |

"Labels, fine-tuned" is the better of 3 and 12 epochs in each draw, chosen on the 38,000
judged comments, which favours it. The models with answers had 3. The thresholds were
set for 80% precision on the 500 rows. On the judged comments, 66 to 78 of 100 were
right.

Here the answers were worth more than on the sample. TF-IDF with 1,500 labels and the
answers got 0.577 and 0.601. With 8,000 labels and no answers it got 0.491 and 0.523. We
did not measure that with the fine-tuned model.

The four other rules were trained with TF-IDF only. `obscene`, where Clef Flash was
wrong, went from 0.033 to 0.026. `threat`, 2 in 1,000, rose from 0.04 to 0.13 in two
draws, far below the 0.41 of Clef Flash itself: 20,000 random texts hold few examples of
a rule that rare. The third draw had no threat among its 500 labels for the threshold,
so we could not measure it.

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

`RUN` is your newest run. Its model needs server 0.13.0 or newer; only Clef Flash
needs 0.14.0 or newer.

`serve.py` waits for the model to load, sends the test rows, and compares the
answers with the training run's. With server 0.13.0 run from source on the L4 and
the model trained on all labels, the first answer came after 24 seconds, average
precision was 0.9101 against 0.9102 in training, and no row was decided
differently at the threshold. One decision at a time took 27 ms at the median.
A model that learned from Clef Flash's answers, on server 0.14.0 run from source,
had 0.8370 against 0.8367, and 1 of 1,607 rows was decided differently.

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

The server returns a probability. It is a score, not the share of such texts that
are really unfair. Compare it with `test.fine-tuned.threshold` in the run's
`report.json`, which is the score that reached the precision you asked for on the
validation rows.

## Use your own labels

1. Write `train.jsonl`, `validation.jsonl` and `test.jsonl`, one object per line:
   `{"text": "...", "label": "unfair"}`. Keep near-copies of a text in one split;
   the recipe refuses a text that is in two. Training rows may also come
   [without a label](#few-labels-and-many-texts-without-one). An optional `types`
   list breaks the report down by kind.
2. Set the class names, the positive class, the precision you need and the
   served model's id in [rules.yaml](rules.yaml).
3. Run `uv run --frozen recipe.py --data <folder>`. It stops if a text is longer
   than `model.max_length` tokens, because SIE refuses such a text and does not
   cut it. The model reads up to 8,192 tokens, so raise the limit if you need to.

To make a new version, train again and give it a new `served_model` id. The old
one keeps serving until you move your callers.

## What this does not show

- Your texts. The size tables rest on one data set, the section on Clef Flash on two.
  Your labels decide which side wins.
- Several classes at once. The recipe trains one yes-or-no question.
- A comparison with an LLM, or a start without any label. If you have none yet,
  start with a model that needs none: [typed decisions](../typed-decisions) asks questions
  of such models.

UNFAIR-ToS: Lippi et al., 2019, in LexGLUE: Chalkidis et al., 2022, CC BY 4.0.
`make_data.py` changes it: a sentence with any unfair term becomes `unfair`, and
a sentence repeated in two splits is dropped from the earlier one.
