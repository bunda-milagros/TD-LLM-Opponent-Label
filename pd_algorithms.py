import json
import os
from math import comb
import numpy as np
import pandas as pd
from constants import *


def load_table(path): # Handle all file extensions 
    if path.endswith(".json"):
        return pd.read_json(path)
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path)


def get_rates(x): # rates for all agents
    after_c = x[x.prev_opp == "C"] # rounds where the opponent played C in t-1
    after_d = x[x.prev_opp == "D"] # rounds where the opponent played D in t-1
    return {
        "gamma": after_c.c.mean() if len(after_c) else np.nan,
        "n_gamma": len(after_c),
        "alpha": after_d.c.mean() if len(after_d) else np.nan,
        "n_alpha": len(after_d),
    }


def generate_transitions(df): # One row per round t >= 2, paired with the opponent's move in t-1
    rows = []
    for _, r in df.iterrows():
        mine = [x.split("You ")[1][0] for x in r.history]
        opp = [x.split("Opponent ")[1][0] for x in r.history]
        for t in range(1, len(mine)):
            rows.append((r.game_id, r.agent_id, r.gender, r.age, r.memory, r.seed, t + 1, opp[t - 1], mine[t] == "C"))
    return pd.DataFrame(rows, columns=["game_id", "agent_id", "gender", "age", "memory", "seed", "round", "prev_opp", "c"])

def generate_log_transitions(log): # Same before but for csv/json
    log = log.sort_values(["agent_id", "round"])
    log = log.assign(prev_opp=log.groupby("agent_id").opp.shift(1)) # opponent action in t-1  -> agent_id unique per round 
    return log[log["round"] >= 2].assign(c=lambda d: d.own == "C") # for t >= 2, check for C
# Sample result: Female γ=0.5 (n=2), α=0 (n=4); Male γ=0 (n=1), α=0 (n=5).

def estimate_rates(log): # Algorithm 1
    x = generate_log_transitions(log) # Read 
    return {gender: get_rates(group) for gender, group in x.groupby("gender")}

def get_transition_matrix(s1, s2): # 4x4 -> each player conditions on the other's last move
    q = np.zeros((4, 4))
    for i, (a, b) in enumerate(STATES): # current state -> a: player action, b: opponent action
        q1 = s1[2] if b == "C" else s1[1] # P(player chooses C) = γ if opponent C, α if D
        q2 = s2[2] if a == "C" else s2[1] # P(opponent chooses C) = γ if player C, α if D
        for j, (x, y) in enumerate(STATES):
            q[i, j] = (q1 if x == "C" else 1 - q1) * (q2 if y == "C" else 1 - q2)
    return q


def expected_payoff(s1, s2, n=PAYOFF_ROUNDS): # Algorithm 2: expected payoff of players over n rounds
    mu = np.array([(s1[0] if a == "C" else 1 - s1[0]) * (s2[0] if b == "C" else 1 - s2[0]) for a, b in STATES])
    q = get_transition_matrix(s1, s2)
    v = np.array([PAYOFFS[state] for state in STATES], dtype=float)
    total = np.zeros(2)
    for _ in range(n):
        total += mu @ v # Total reward per round
        mu = mu @ q # distrbution next round
    return total


def get_payoff_matrix(strategies, n=PAYOFF_ROUNDS): # Row player's payoff against each column strategy
    names = list(strategies)
    return pd.DataFrame(
        [[expected_payoff(strategies[r], strategies[c], n)[0] for c in names] for r in names],
        index=names,
        columns=names,
    )


def mean_field(rates, counts, start, n): # Algorithm 3: opponents re-paired randomly every round
    """
        counts: unique player per gender
        start: observed proportion
    """
    genders = sorted(counts) # order ['Female', 'Male']
    total = sum(counts.values()) # N
    w = np.array([[(counts[h] - (g == h)) / (total - 1) for h in genders] for g in genders]) # W[g][h]
    alpha = np.array([rates[g]["alpha"] for g in genders])
    gamma = np.array([rates[g]["gamma"] for g in genders])
    a = w * (gamma - alpha)[:, None] # A[g][h] = W[g][h]·(γ_g − α_g)
    x = np.array([start[g] for g in genders], dtype=float)
    path = [x]
    for _ in range(n - 1):
        x = a @ x + alpha # x(t+1) = A x(t) + κ  where κ = α
        path.append(x)
    return {
        "genders": genders,
        "matrix": a,
        "trajectory": np.array(path),  # Model prediction per round
    }
# Sample
"""
A = `[[0.167, 0.333], [0, 0]]`
Female: `1 → 0.167 → 0.028 → 0.005`
Observed: `1 → 0.5 → 0 → 0`
γ_F uses only 2 pair from 6 players in experiment
"""


def paired_contrast(calls, label_a, label_b): # Algorithm 4 here = Algorithm 1 of the article: same history under both labels, eq. (phat), (d), (dbar)
    pivot = calls.groupby(["history_id", "label"]).c.mean().unstack()
    diffs = (pivot[label_a] - pivot[label_b]).dropna()
    return {
        "mean_diff": float(diffs.mean()),
        "positive": int((diffs > REF_TOLERANCE).sum()),
        "negative": int((diffs < -REF_TOLERANCE).sum()),
        "zero": int((diffs.abs() <= REF_TOLERANCE).sum()),
        "histories": len(diffs),
    }


def sign_test(positive, negative): # Exact two-sided sign test, eq. (sign) of the article; histories with zero difference do not take part
    n = positive + negative
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(positive, negative) + 1)) / 2 ** n)


def run_algorithms(log, calls):
    rates = estimate_rates(log)
    print("Algorithm 1 -- rates:", rates)
    female = (1.0, rates["Female"]["alpha"], rates["Female"]["gamma"])
    payoff = expected_payoff(female, STRATEGIES["direct_reciprocity"], REF_PAYOFF_ROUNDS)
    print("Algorithm 2 -- payoff (female, direct_reciprocity):", payoff)
    counts = log.groupby("gender").agent_id.nunique().to_dict()
    first = log[log["round"] == 1].assign(c=lambda d: (d.own == "C").astype(float))
    x0 = first.groupby("gender").c.mean().to_dict()
    field = mean_field(rates, counts, x0, log["round"].max())
    print("Algorithm 3 -- trajectory:\n", field["trajectory"], "")
    contrast = paired_contrast(calls.assign(c=(calls.choice == "C").astype(float)), *REF_CONTRAST)
    print("Algorithm 4 -- contrast:", contrast)
    return {
        "rates": {g: {k: (None if pd.isna(v) else float(v)) for k, v in r.items()} for g, r in rates.items()},
        "payoff": [float(v) for v in payoff],
        "mean_field": {
            "genders": field["genders"],
            "trajectory": field["trajectory"].round(6).tolist(),
        },
        "contrast": contrast,
    }


def compare_outputs(actual, expected, path=""):
    if isinstance(expected, dict):
        return all(compare_outputs(actual[k], v, f"{path}/{k}") for k, v in expected.items())
    if isinstance(expected, list):
        return all(compare_outputs(a, e, f"{path}[{i}]") for i, (a, e) in enumerate(zip(actual, expected)))
    if isinstance(expected, (int, float)) and expected is not None:
        ok = abs(actual - expected) <= 1e-5
    else:
        ok = actual == expected
    if not ok:
        print(f"ERROR -- Mismatch at {path}: {actual} != {expected}")
    return ok


def run_reference(log_path=REF_INPUT_LOG, calls_path=REF_CALLS, expected_path=REF_EXPECTED, output_path=REF_OUTPUT): # Reference input -> output.json -> check against expected_output.json
    result = run_algorithms(load_table(log_path), load_table(calls_path))
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)
    with open(expected_path) as f:
        expected = json.load(f)
    print("Checking...:", "OK" if compare_outputs(result, expected) else "FAILED")


def run_payoff_matrix(): # Payoff matrix of the special strategies vs the observed female strategy (not in the article)
    x = generate_transitions(pd.read_parquet(REPLICATION_PATH))
    rates = get_rates(x[x.gender == "Female"])
    strategies = {**STRATEGIES, "female_observed": (1.0, rates["alpha"], rates["gamma"])}
    table = get_payoff_matrix(strategies)
    print(table.round(1).to_string())
    return table


if __name__ == "__main__":
    run_reference()
