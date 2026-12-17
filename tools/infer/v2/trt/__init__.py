"""Lazy, task-specific OpenOCRv2 TensorRT entry points."""
from .hub import MODEL_ID, download_model, load_models

__all__ = ['MODEL_ID', 'download_model', 'load_models']
