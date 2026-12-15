"""Scene core: versioned SceneState, single-writer SceneStore, commands, undo, snapshots, synthetic fixtures.

```python
store = SceneStore(fixtures.make("boxes3"), seed=0)
store.state                  # SceneView (implements contracts.SceneState); read-only arrays
store.commit(cmd)            # CommitResult; payloads documented in pcharness.scene.store
store.snapshot(path); SceneStore.restore(path)
store.history                # list[CommitRecord]
```
"""

from pcharness.scene import fixtures
from pcharness.scene.loaded import LoadedScene
from pcharness.scene.snapshot import atomic_write_npz
from pcharness.scene.store import (
    GEOMETRY_KINDS,
    MEMBERSHIP_KINDS,
    CommitRecord,
    SceneStore,
    SceneView,
    compute_fingerprint,
)

__all__ = ["GEOMETRY_KINDS", "MEMBERSHIP_KINDS", "CommitRecord", "LoadedScene", "SceneStore", "SceneView",
           "atomic_write_npz", "compute_fingerprint", "fixtures"]
