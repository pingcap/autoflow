"""Compatibility import for existing callers of the shared model limits."""

from local_embedding_reranker.limits import inference_batches as local_model_batches

__all__ = ["local_model_batches"]
