# Model licences

SIE itself is Apache 2.0. The models it serves are not part of SIE: each one has
its own licence, and SIE downloads the weights from their publisher when the
model loads. Check the licence of a model before you use it.

Each config in [`packages/sie_server/models`](../packages/sie_server/models) has
a `license` field with the licence its model card gives, at the pinned revision
where the config pins one. If the publisher has since changed the licence of the
same weights, the field has the current one. The values are:

- a Hugging Face licence id, such as `apache-2.0` or `cc-by-nc-4.0`;
- the card's own name for a custom licence, or `other` when it has no name;
- `unknown` when the card gives no licence.

The field is a pointer, not legal advice. The model card and the licence file in
the model repository are authoritative.

## Non-commercial models

These licences do not allow commercial use of the weights. The Python server
serves the models, and logs one warning each time it loads one.

| Model | `license` |
|---|---|
| `Linq-AI-Research/Linq-Embed-Mistral` | `cc-by-nc-4.0` |
| `Salesforce/SFR-Embedding-2_R` | `cc-by-nc-4.0` |
| `Salesforce/SFR-Embedding-Mistral` | `cc-by-nc-4.0` |
| `jackboyla/glirel-large-v0` | `cc-by-nc-sa-4.0` |
| `jinaai/jina-colbert-v2` | `cc-by-nc-4.0` |
| `jinaai/jina-reranker-v2-base-multilingual` | `cc-by-nc-4.0` |
| `lightonai/Reason-ModernColBERT` | `cc-by-nc-4.0` |
| `naver/splade-cocondenser-selfdistil` | `cc-by-nc-sa-4.0` |
| `naver/splade-v3` | `cc-by-nc-sa-4.0` |
| `nvidia/NV-Embed-v2` | `cc-by-nc-4.0` |
| `nvidia/llama-embed-nemotron-8b` | `customized-nscl-v1` |
| `nvidia/llama-nemoretriever-colembed-3b-v1` | `customized-nscl-v1` |
| `nvidia/nemotron-colembed-vl-4b-v2` | `cc-by-nc-4.0` |

`customized-nscl-v1` is the NVIDIA licence in the repository of each model. It allows
non-commercial use only.

## Models without a stated licence

These model cards give no licence. Loading them logs no warning.

| Model | `license` |
|---|---|
| `openai/clip-vit-base-patch32` | `unknown` |
| `openai/clip-vit-large-patch14` | `unknown` |

## Your own model configs

Set `license` in a model config you add. It is optional, and it does not change
how the model is served. A value that starts with `cc-by-nc`, or
`customized-nscl-v1`, logs the warning above.

The field needs SIE 0.14.0 or later.
[Earlier versions reject a config that has it](../COMPATIBILITY.md#model-configs-with-a-license-field-0140-or-later).
