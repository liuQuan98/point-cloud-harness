"""Agent orchestration: prompt projection of the ``pch/1`` protocol, loop, image retention, object ledger, finalisation.


```python
from pcharness.agent import Agent, PromptConfig, ImageRetention, make_llm
agent = Agent(engine, make_llm("mock:script.txt", max_requests=8), PromptConfig(), ImageRetention(keep_last=3))
outcome = agent.run(task, max_requests=8)        # EpisodeOutcome (state, outcome, requests, images, usage, ...)
```

Modules: :mod:`.prompt` (system prompt, sections A-H), :mod:`.context` (conversation, image retention),
:mod:`.loop` (``Agent``), :mod:`.backends` (LLM selection, scripted mock policy, agent-safe task files).
The agent never imports ``pcharness.eval`` and never sees GT.
"""

from pcharness.agent.backends import ScriptPolicy, TaskSpec, is_live, load_task, make_llm, task_from_dict
from pcharness.agent.context import Conversation, ImageRetention, caption
from pcharness.agent.loop import DEFAULT_INITIAL_VIEWS, Agent, EpisodeOutcome, PromptConfig
from pcharness.agent.prompt import build_system_prompt, estimate_tokens

__all__ = ["Agent", "Conversation", "DEFAULT_INITIAL_VIEWS", "EpisodeOutcome", "ImageRetention", "PromptConfig",
           "ScriptPolicy", "TaskSpec", "build_system_prompt", "caption", "estimate_tokens", "is_live", "load_task",
           "make_llm", "task_from_dict"]
