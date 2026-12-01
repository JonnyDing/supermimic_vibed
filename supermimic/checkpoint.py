"""Save checkpoints atomically in their destination directory."""
import os
from pathlib import Path
import shutil
import tempfile

import torch


def save_checkpoint(state: dict, path: Path) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False) as f:
        temporary = Path(f.name)
    try:
        torch.save(state, temporary)
        os.replace(temporary, path)
    except (OSError, RuntimeError) as error:
        free = shutil.disk_usage(path.parent).free / 2**20
        raise RuntimeError(f"Could not save {path} ({free:.0f} MiB free during write). "
                           "Check destination space, quota and I/O errors.") from error
    finally:
        temporary.unlink(missing_ok=True)
