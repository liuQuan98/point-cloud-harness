"""Tool specs, implementations and the prompt-facing tool reference.

```python
from pcharness.tools import ToolRegistry, promptdoc
reg = ToolRegistry.default("T1", edit=False)    # specs() covers every track; the engine gates track/edit
eng = Engine(store, Renderer(), reg, run_dir, track="T1", edit=False)
print(promptdoc.render(reg))                    # section F for the registry's track and edit flag
```

Every protocol tool is available, including ``select.grow`` and ``candidate.propose``'s ``region``.
``UNAVAILABLE`` lists tools whose backend is missing (none now).
"""

from pcharness.tools import promptdoc
from pcharness.tools.registry import IMPLEMENTATIONS, UNAVAILABLE, ToolEnv, ToolRegistry
from pcharness.tools.specs import PROMPT_META, TOOL_SPECS, PromptMeta

__all__ = ["IMPLEMENTATIONS", "PROMPT_META", "TOOL_SPECS", "UNAVAILABLE", "PromptMeta", "ToolEnv", "ToolRegistry",
           "promptdoc"]
