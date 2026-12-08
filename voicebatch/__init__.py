"""Two-seat voice batch viewer: shared ordered corpus, masked-batch training."""

__all__ = ["corpus", "model", "trainer", "audio", "orchestrator", "cli", "studio"]

N_CLASSES = 8
N_FEATURES = 4
BATCH_SIZE = 8
N_MASTER_UTTERANCES = 72
