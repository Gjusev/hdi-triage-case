import numpy as np

from triage.config import Config


class Embedder:
    """Maps texts to unit vectors.

    The E5 family requires every input to start with "query: " (see the model card). The
    prefix is applied here once, so that no caller can forget it.
    """

    def __init__(self, cfg: Config):
        # Imported lazily: the unit tests use a fake embedder and do not need torch.
        import transformers
        from sentence_transformers import SentenceTransformer

        transformers.logging.disable_progress_bar()  # hide the one-off "Loading weights" bar
        self.model_name = cfg.embedding_model
        self._model = SentenceTransformer(cfg.embedding_model, device=cfg.device)
        self._model.max_seq_length = cfg.max_seq_tokens  # longer texts are cut, never an error
        self._batch_size = cfg.batch_size
        self._prompt = cfg.query_prefix
        self.dim = int(self._model.get_embedding_dimension())

    def encode(self, texts) -> np.ndarray:
        """Return one unit vector (float32, shape [dim]) per text, in input order."""
        texts = list(texts)
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = self._model.encode(
            texts,
            prompt=self._prompt,
            batch_size=self._batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)
