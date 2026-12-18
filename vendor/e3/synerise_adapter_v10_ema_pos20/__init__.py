"""ScaleMatch v4 adapter for Synerise UBM.

The v4 package restores the original MBD-v15 pretrain-then-finetune protocol
while remaining isolated from both the original MBD code and the v1 Synerise
adapter.
"""

from .config import load_config

__all__ = ["load_config"]
