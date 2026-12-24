#!/usr/bin/env python3
"""Convenient CLI wrapper to train XHand tasks with mjlab.

Example (on GPU host haining14, pinning free RTX 3090 GPU 2 per ADR-008):
    CUDA_VISIBLE_DEVICES=2 ~/xhand-reorient-mjlab/.venv/bin/python scripts/train_xhand.py \
        XHandRight-BlindSpinZ-50Hz --env.scene.num-envs 4096 --agent.max-iterations 1000
"""
from __future__ import annotations

import xhand_reorient.tasks  # noqa: F401  # ensure XHand tasks are registered
from mjlab.scripts.train import main

if __name__ == "__main__":
    main()
