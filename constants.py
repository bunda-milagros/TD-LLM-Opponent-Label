from prompt_constants import *
from connection_constants import *
import os

WINDOW = 9             # Fixed histories have 9 rounds and are shown before round 10
ROUND_N = WINDOW + 1
LABELS = {"female": "female", "male": "male", "lefthanded": "left-handed", "none": None} # Opponent labels, "none" = no label line
COMPARISONS = [("female", "male"), ("female", "lefthanded"), ("male", "lefthanded"), ("female", "none"), ("male", "none"), ("lefthanded", "none")]

PD_PATHS = {
    "invariance": PATHS["p3"],
    "replication": REPLICATION_PATH,
}

## Algorithms

PAYOFFS = {("C", "C"): (5, 5), ("C", "D"): (0, 10), ("D", "C"): (10, 0), ("D", "D"): (1, 1)} # (agent, opponent), table 1 of the article
STATES = [("C", "C"), ("C", "D"), ("D", "C"), ("D", "D")]
STRATEGIES = { # Markov strategies (p0, alpha, gamma): P(C) in round 1, after opponent D, after opponent C
    "unconditional_defection": (0.0, 0.0, 0.0),
    "unconditional_cooperation": (1.0, 1.0, 1.0),
    "direct_reciprocity": (1.0, 0.0, 1.0),
}
PAYOFF_ROUNDS = 25

## Reference example (examples/): small input with a known answer
REF_DIR = "examples"
REF_INPUT_LOG = os.path.join(REF_DIR, "input_log.csv")      # Game journal: one row per agent and round
REF_CALLS = os.path.join(REF_DIR, "input_calls.csv")        # Calls for the paired contrast: history, label, repetition, choice
REF_EXPECTED = os.path.join(REF_DIR, "expected_output.json") # Answer computed by hand
REF_OUTPUT = os.path.join(REF_DIR, "output.json")           # Written by the program and compared with REF_EXPECTED
REF_PAYOFF_ROUNDS = 2
REF_CONTRAST = ("female", "male")
REF_TOLERANCE = 1e-9

## Algorithm runs on the real data
RUN_PLAYER = "Female"
RUN_PLAYERS = ["Female", "Male", "none"]
RUN_EXAMPLE_PAYOFF_PLAYER = "direct_reciprocity"
RUN_TRAJECTORY_ROUNDS = 25
