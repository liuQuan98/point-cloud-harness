"""Dataset access: roots, adapter registry, adapters (S3DIS, synthetic, ScanNet v2, Structured3D).

```python
from pcharness.data import roots, load_scene
scene = load_scene("s3dis", "Area_5/office_19", voxel_m=0.02)   # LoadedScene
roots().profile, roots()["s3dis"]
```

Every path to a dataset goes through :func:`roots` (``configs/data.yaml``). Datasets are read-only. GT files are
never opened here: adapters only record their paths in a sidecar manifest that ``pcharness.eval`` reads.
"""

from pcharness.data import s3dis, scannet, structured3d, synthetic  # noqa: F401  (register adapters)
from pcharness.data.adapters import (
    DatasetAdapter,
    atomic_save_npy,
    get_adapter,
    list_adapters,
    load_scene,
    register_adapter,
    sidecar_path,
    write_sidecar_manifest,
)
from pcharness.data.roots import PROFILE_ENV, DataRoots, profiles, roots
from pcharness.data.voxel import voxel_representatives
from pcharness.scene.loaded import LoadedScene

__all__ = ["PROFILE_ENV", "DataRoots", "DatasetAdapter", "LoadedScene", "atomic_save_npy", "get_adapter",
           "list_adapters", "load_scene", "profiles", "register_adapter", "roots", "sidecar_path",
           "voxel_representatives", "write_sidecar_manifest"]
