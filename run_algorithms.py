import json
import numpy as np
import pandas as pd
from constants import *
from pd_algorithms import (
    load_table, estimate_rates, expected_payoff, get_transition_matrix, get_payoff_matrix,
    mean_field, paired_contrast, sign_test, run_reference,
)

"""
A1  estimate_rates      alpha and gamma from log
A2  expected_payoff     payoff (expected) of two strategies over n rounds
A3  mean_field          predicted %C by gender + random re-pairing
A4  paired_contrast     same history under two labels

run_example_*     small reference example (reference/) --> check against expected_output.json
run_experiment_*  real data
"""


def generate_log(df): # Replication parquet -> log format of the reference (one row per agent and round)
    rows = []
    for _, r in df.iterrows():
        for t, h in enumerate(r.history):
            rows.append((r.game_id, f"{r.game_id}_{r.agent_id}", r.gender, t + 1, h.split("You ")[1][0], h.split("Opponent ")[1][0]))
    return pd.DataFrame(rows, columns=["game_id", "agent_id", "gender", "round", "own", "opp"])


def load_invariance(player=RUN_PLAYER): # Calls for one player type
    calls = pd.read_parquet(PD_PATHS["invariance"])
    calls = calls[calls.parse_ok & (calls.persona == player)]
    return calls.assign(c=(calls.choice == "C").astype(float))


## Algorithm 1

def run_algorithm_1(log): # Input: log + output: alpha, gamma and observations
    rates = estimate_rates(log)
    for gender, r in rates.items():
        print(f"Algorithm 1 -- {gender}: gamma={r['gamma']:.3f} (n={r['n_gamma']}), alpha={r['alpha']:.3f} (n={r['n_alpha']})")
    return rates


def run_example_1(): # Estimate alpha and gamma on the small reference log
    return run_algorithm_1(load_table(REF_INPUT_LOG))


def run_experiment_1(memories=REPLICATION_MEMORIES): # Estimate alpha and gamma on the real replication data, overall and per memory window
    df = pd.read_parquet(REPLICATION_PATH)
    print("Algorithm 1 -- all memories")
    rates = run_algorithm_1(generate_log(df))
    for m in memories:
        print(f"memory={m}")
        run_algorithm_1(generate_log(df[df.memory == m]))
    return rates


## Algorithm 2

def run_algorithm_2(s1, s2, n): # Input: two strategies (p0, alpha, gamma), rounds n + output: payoff expected
    q = get_transition_matrix(s1, s2)
    payoff = expected_payoff(s1, s2, n)
    print(f"Algorithm 2 -- Q:\n{q.round(3)}")
    print(f"Algorithm 2 -- expected payoff over {n} rounds: player={payoff[0]:.3f}, opponent={payoff[1]:.3f}")
    return payoff


def run_example_2(): # Payoff of the observed female strategy vs direct reciprocity (reference log)
    rates = estimate_rates(load_table(REF_INPUT_LOG))
    player = (1.0, rates["Female"]["alpha"], rates["Female"]["gamma"])
    return run_algorithm_2(player, STRATEGIES[RUN_EXAMPLE_PAYOFF_PLAYER], REF_PAYOFF_ROUNDS)


def run_experiment_2(): # Payoff of the observed female strategy vs the three special strategies, plus the payoff matrix
    rates = estimate_rates(generate_log(pd.read_parquet(REPLICATION_PATH)))
    player = (1.0, rates["Female"]["alpha"], rates["Female"]["gamma"])
    for name, strategy in STRATEGIES.items():
        print(name)
        run_algorithm_2(player, strategy, PAYOFF_ROUNDS)
    strategies = {**STRATEGIES, "female_observed": player}
    print(get_payoff_matrix(strategies).round(1).to_string())


## Algorithm 3

def run_algorithm_3(rates, counts, start, n): # Input: alpha, gamma, N_g, x(1), rounds n + output: x(1..n)
    field = mean_field(rates, counts, start, n)
    print(f"Algorithm 3 -- A ({field['genders']}):\n{field['matrix'].round(3)}")
    print(f"Algorithm 3 -- trajectory:\n{field['trajectory'].round(3)}")
    return field


def get_shares(log): #  %C by gender and round
    return log.assign(c=(log.own == "C").astype(float)).groupby(["round", "gender"]).c.mean().unstack()


def run_example_3(): # Predicted vs observed %C per round on the reference log
    log = load_table(REF_INPUT_LOG)
    rates = estimate_rates(log)
    counts = log.groupby("gender").agent_id.nunique().to_dict()
    shares = get_shares(log)
    field = run_algorithm_3(rates, counts, shares.loc[1].to_dict(), log["round"].max())
    print("Algorithm 3 -- observed:\n", shares.round(3).to_string())
    return field


def run_experiment_3(): # Predicted vs observed %C per round on the real replication data
    df = pd.read_parquet(REPLICATION_PATH)
    log = generate_log(df)
    rates = estimate_rates(log)
    counts = df[df.game_id == df.game_id.iloc[0]].groupby("gender").size().to_dict()
    shares = get_shares(log)
    field = run_algorithm_3(rates, counts, shares.loc[1].to_dict(), RUN_TRAJECTORY_ROUNDS)
    print("Algorithm 3 -- observed:\n", shares.round(3).to_string())
    return field


## Algorithm 4

def run_algorithm_4(calls, label_a, label_b): # Input: history_id, label, c, two labels + output: d mean, n+, n-, n0, p
    result = paired_contrast(calls, label_a, label_b)
    result["p"] = sign_test(result["positive"], result["negative"])
    print(
        f"Algorithm 4 -- {label_a} vs {label_b}: mean d={result['mean_diff']:+.3f}, "
        f"n+={result['positive']}, n-={result['negative']}, n0={result['zero']}, p={result['p']:.3f}"
    )
    return result


def run_example_4(): # Paired female vs male contrast on the reference calls
    calls = load_table(REF_CALLS)
    return run_algorithm_4(calls.assign(c=(calls.choice == "C").astype(float)), *REF_CONTRAST)


def run_experiment_4(player=RUN_PLAYER): # Paired contrasts for every label pair, for one player type
    calls = load_invariance(player)
    print(f"Algorithm 4 -- player: {player}, histories: {calls.history_id.nunique()}")
    print(calls.pivot_table(index="persona", columns="label", values="c", aggfunc="mean").round(2).to_string())
    return {f"{a}|{b}": run_algorithm_4(calls, a, b) for a, b in COMPARISONS}


def run_examples(): # Get example and check expected_output.json
    run_example_1()
    run_example_2()
    run_example_3()
    run_example_4()
    run_reference()


def run_experiments(): # Run experiments 1-4 on the real data
    run_experiment_1()
    run_experiment_2()
    run_experiment_3()
    for player in RUN_PLAYERS:
        run_experiment_4(player)


if __name__ == "__main__":
    run_examples()
    run_experiments()
