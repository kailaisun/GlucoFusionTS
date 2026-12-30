"""Defaults shared by training, evaluation and the command-line entry points."""

HISTORY = 96
STRIDE = 12
HORIZONS = (15, 30, 45, 60, 75, 90)

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
DROPOUT = 0.1
BATCH_SIZE = 32
MAX_EPOCHS = 30
PATIENCE = 5
