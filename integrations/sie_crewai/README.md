# sie-crewai

SIE integration for CrewAI.

## Installation

```bash
pip install sie-crewai
```

## Usage

The snippets call a server on this machine. A server that requires a token, as the
`sie-server` images do from 0.14.0, needs it in the environment. The tools send
`SIE_API_KEY` only to the server that `SIE_BASE_URL` names:

```bash
export SIE_BASE_URL=http://localhost:8080
export SIE_API_KEY="<token>"   # the server's SIE_AUTH_TOKEN
```

### Embeddings (via OpenAI-compatible API)

SIE provides an OpenAI-compatible `/v1/embeddings` endpoint, so you can use it directly with CrewAI's OpenAI provider.
This needs CrewAI 0.201 or newer, because older versions read this configuration differently:

```python
import os

from crewai import Crew, Agent, Task

base_url = os.environ.get("SIE_BASE_URL", "http://localhost:8080")

crew = Crew(
    agents=[...],
    tasks=[...],
    memory=True,
    embedder={
        "provider": "openai",
        "config": {
            "model_name": "BAAI/bge-m3",
            "api_base": f"{base_url}/v1",
            # The OpenAI client needs a value even when the server requires no token.
            "api_key": os.environ.get("SIE_API_KEY", "not-needed"),
        }
    }
)
```

### Reranker Tool

Use `SIERerankerTool` to rerank documents in agent workflows:

```python
import os

from crewai import Agent
from sie_crewai import SIERerankerTool

reranker = SIERerankerTool(
    base_url=os.environ.get("SIE_BASE_URL", "http://localhost:8080"),
    model="jinaai/jina-reranker-v2-base-multilingual",
)

agent = Agent(
    role="Research Analyst",
    goal="Find the most relevant information",
    backstory="Expert at judging which documents answer a question.",
    tools=[reranker],
)
```

### Extractor Tool

Use `SIEExtractorTool` to extract entities from text:

```python
import os

from crewai import Agent
from sie_crewai import SIEExtractorTool

extractor = SIEExtractorTool(
    base_url=os.environ.get("SIE_BASE_URL", "http://localhost:8080"),
    model="urchade/gliner_multi-v2.1",
    labels=["person", "organization", "location"],
)

agent = Agent(
    role="Information Extractor",
    goal="Extract key entities from documents",
    backstory="Expert at finding names in text.",
    tools=[extractor],
)
```
