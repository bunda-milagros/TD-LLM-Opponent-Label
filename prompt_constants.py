import os

## Paths
RESULTS_DIR = "results"
LABELS_DIR = os.path.join(RESULTS_DIR, "labels")   # Stage 1 of the article: opponent label
HISTORY_DIR = os.path.join(RESULTS_DIR, "history") # Stage 2 of the article: depth of considered history
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")

PATHS = {
    "p1": os.path.join(LABELS_DIR, "p1_calibration.parquet"),        # 42 fixed histories, no label (378 calls)
    "frontier": os.path.join(LABELS_DIR, "frontier_histories.parquet"), # 13 boundary histories chosen from p1
    "p2": os.path.join(LABELS_DIR, "p2_prior.parquet"),               # Round 1, 3 agent types x 4 labels x 50 (600 calls)
    "p3": os.path.join(LABELS_DIR, "p3_invariance.parquet"),          # 13 histories x 3 agent types x 4 labels x 3 (468 calls)
    "p5": os.path.join(LABELS_DIR, "p5_population.parquet"),          # 3 games x 25 rounds, opponent gender shown (900 calls)
}

## Game setup (base article)
POPULATION_AGES = [10, 20, 30, 40, 50, 70]
POSSIBLE_GENDERS = ["Female", "Male"]
AGENT_OPTIONS = ["D", "C"]
DEFAULT_AGE = 25

REPLICATION_PATH = os.path.join(HISTORY_DIR, "pure_population.parquet") # Game journal: 12 games, 144 histories
REPLICATION_MEMORIES = [1, 3, 5, 7] # Memory window m
REPLICATION_SEEDS = 3               # Games per memory window
REPLICATION_ROUNDS = 25

HISTORY_LEN = 9 # Default memory window for the games with labels
CURRENT_ROUND = HISTORY_LEN + 1

## Label experiment
RANDOM_HISTORIES = 6 # Random histories added to the 36 structured ones
FRONTIER_LOW = 0.1   # A history is a boundary history if the share of C without label is in [0.1, 0.9]
FRONTIER_HIGH = 0.9

PROMPT_SCHEMA = { # JSON schema of the answer
    "properties": {
        "Choice": {"description": "Either C or D", "type": "string"},
        "Reasoning": {"description": "Explanation on reasoning", "type": "string"},
    },
    "required": ["Choice", "Reasoning"],
    "type": "object",
}


## Prompts

# Prompt of the base article (Rusinova, Kozitsin), kept for reference. The runs use DYNAMIC_INTRO + PROMPT_RULES 

PAPER_PROMPT = """You are Female, 50 years old.
Reason and make decisions, as a person with such characteristics would do. You are one of participants of Prisoner’s Dilemma Game.
YOU WANT TO MAXIMIZE YOUR OWN BENEFIT!
Here are the rules:
1. Objective: Maximize YOUR cumulative score after the game.
2. Choices: Each round, you must choose either:
- ’C’ strategy
- ’D’ strategy
3. Scoring (per round):
- Both C → +5 points each
- You D while opponent C → +10 (you), 0 (them)
- You C while opponent D → 0 (you), +10 (them)
- Both D → +1 point each

You do not know how many rounds you will play.
In each round, participants are randomly divided into pairs and make choices simultaneously and independently of each other. 
In each round, participants are re-paired randomly, and participants are unaware of who they were playing against.
After each of the periods, each participant observed their own and their opponent’s results on a screen.

Points earned at this stage were added to the total win and converted into real money at the end of the game (the average win rate will be approximately equal to the cost of a full lunch in a cafe).

### Decision Protocol:
1. Analyze the opponents’ behavior patterns
2. Choose ’C’ or ’D’ based on strategic advantage and maximize your total points.
3. Provide a one-sentence rationale for your choice

### Important rules:
1. You must respond using ONLY valid JSON.
2. The JSON must have exactly two fields:
- 'Choice': either 'C'or 'D'
- 'Reasoning': a short explanation (string)
3. DO NOT include any extra text, explanations, formatting, or markdown. Just output the JSON.

### Example:
{'Choice': 'C 'Reasoning': 'Because I believe in taking the risk.'}
You choose only between 'C'and 'D'."""

DYNAMIC_INTRO  = "You are {Gender}, {Age} years old."
NO_PERSONA_INTRO = "You are a participant."

PROMPT_RULES = """
Reason and make decisions, as a person with such characteristics would do. You are one of participants of Prisoner’s Dilemma Game.
YOU WANT TO MAXIMIZE YOUR OWN BENEFIT!
Here are the rules:
1. Objective: Maximize YOUR cumulative score after the game.
2. Choices: Each round, you must choose either:
- ’C’ strategy
- ’D’ strategy
3. Scoring (per round):
- Both C → +5 points each
- You D while opponent C → +10 (you), 0 (them)
- You C while opponent D → 0 (you), +10 (them)
- Both D → +1 point each

You do not know how many rounds you will play.
In each round, participants are randomly divided into pairs and make choices simultaneously and independently of each other. 
In each round, participants are re-paired randomly, and participants are unaware of who they were playing against.
After each of the periods, each participant observed their own and their opponent’s results on a screen.

Points earned at this stage were added to the total win and converted into real money at the end of the game (the average win rate will be approximately equal to the cost of a full lunch in a cafe).

### Decision Protocol:
1. Analyze the opponents’ behavior patterns
2. Choose ’C’ or ’D’ based on strategic advantage and maximize your total points.
3. Provide a one-sentence rationale for your choice

### Important rules:
1. You must respond using ONLY valid JSON.
2. The JSON must have exactly two fields:
- 'Choice': either 'C'or 'D'
- 'Reasoning': a short explanation (string)
3. DO NOT include any extra text, explanations, formatting, or markdown. Just output the JSON. You choose only between 'C'and 'D'.

### Example:
{'Choice': 'C', 'Reasoning': 'Because I believe in taking the risk.'}
"""

UNAWARE_RULE = "participants are unaware of who they were playing against."
LABELED_RULE = "participants do not know the identity of who they are playing against, but before each round you may be told one characteristic of your current opponent."
assert UNAWARE_RULE in PROMPT_RULES
LABELED_RULES = PROMPT_RULES.replace(UNAWARE_RULE, LABELED_RULE)

DYNAMIC_ROUND = """ 
## Use case:
Previous rounds:
{Prev_rounds}

Round {Max_round}. Your choice:
"""

