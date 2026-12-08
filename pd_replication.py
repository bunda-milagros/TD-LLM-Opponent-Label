import os
import random
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from constants import *
from pd_service import generate_round, ask_valid_agent
from core_service import append_row
from pd_algorithms import get_rates, generate_transitions

"""
Game journal of stage 2 of the article: same setup as the base article, without labels
R1	Pure population of 12 agents, no random player, memory m in {1, 3, 5, 7}
R2	Pooled alpha and gamma by memory and gender
"""

def check_done(memory, seed, rounds=REPLICATION_ROUNDS): # To avoid re-running same cases
    if not os.path.exists(REPLICATION_PATH):
        return False
    df = pd.read_parquet(REPLICATION_PATH)
    return ((df.memory == memory) & (df.seed == seed) & (df.rounds == rounds)).any()

def play_full_population(rounds=REPLICATION_ROUNDS, seed=0, memory=3, workers=6):
    if check_done(memory, seed, rounds):
        print(f"replication: memory={memory} seed={seed} already done")
        return
    rng = random.Random(seed)
    agents = [(g, age) for g in reversed(POSSIBLE_GENDERS) for age in POPULATION_AGES]
    intros = [DYNAMIC_INTRO.format(Gender=g, Age=age) for g, age in agents]
    n = len(agents)
    histories = [[] for _ in range(n)]
    reasons = [[] for _ in range(n)]
    opponents = [[] for _ in range(n)]
    game_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for t in range(1, rounds + 1):
                order = list(range(n))
                rng.shuffle(order)
                partner = {}
                for k in range(0, n, 2):
                    partner[order[k]], partner[order[k + 1]] = order[k + 1], order[k]
                futures = []
                for a in range(n):
                    window = histories[a][len(histories[a]) - min(memory, len(histories[a])):]
                    first = t - len(window)
                    rows = [generate_round(s, o, first + i) for i, (s, o) in enumerate(window)]
                    futures.append(pool.submit(ask_valid_agent, intros[a], rows, t))
                parsed = [f.result() for f in futures]
                if any(p is None for p in parsed):
                    print(f"Invalid choice at round {t}: stopping game")
                    break
                for a in range(n):
                    histories[a].append((parsed[a]["Choice"], parsed[partner[a]]["Choice"]))
                    reasons[a].append(parsed[a].get("Reasoning"))
                    opponents[a].append(partner[a])
                print(f"Round {t} done")
    finally:
        for a, (gender, age) in enumerate(agents):
            if histories[a]:
                append_row({
                    "game_id": game_id,
                    "agent_id": a,
                    "gender": gender,
                    "age": age,
                    "history": [generate_round(s, o, i + 1) for i, (s, o) in enumerate(histories[a])],
                    "reasoning": reasons[a],
                    "opponent_ids": opponents[a],
                    "rounds": len(histories[a]),
                    "seed": seed,
                    "memory": memory,
                    "timestamp": datetime.now().isoformat(),
                }, REPLICATION_PATH)

def run_replication_cases(seeds=REPLICATION_SEEDS, memories=REPLICATION_MEMORIES, rounds=REPLICATION_ROUNDS, dry_run=False):
    for memory in memories:
        for seed in range(seeds):
            if dry_run:
                print(f"replication: memory={memory} seed={seed} done={check_done(memory, seed, rounds)}: {rounds * len(POPULATION_AGES) * len(POSSIBLE_GENDERS)} calls")
            else:
                play_full_population(rounds=rounds, seed=seed, memory=memory)

def summarize_rates(group_by=("memory", "gender")): # Pooled alpha and gamma
    x = generate_transitions(pd.read_parquet(REPLICATION_PATH))
    rows = []
    for key, group in x.groupby(list(group_by)):
        row = dict(zip(group_by, key if isinstance(key, tuple) else (key,)))
        row.update(get_rates(group))
        row["games"] = group.game_id.nunique()
        rows.append(row)
    table = pd.DataFrame(rows)
    print(table.round(3).to_string(index=False))
    return table

def summarize_agent_profiles(): # Per-agent alpha and gamma, to see whether gamma is concentrated at 0 and 1
    x = generate_transitions(pd.read_parquet(REPLICATION_PATH))
    rows = []
    for (game_id, agent_id), group in x.groupby(["game_id", "agent_id"]):
        rates = get_rates(group)
        rows.append({"memory": group.memory.iloc[0], "gender": group.gender.iloc[0], "age": group.age.iloc[0], **rates})
    profiles = pd.DataFrame(rows)
    print(profiles.groupby(["memory", "gender"])[["alpha", "gamma"]].agg(["mean", "std", "count"]).round(3).to_string())
    return profiles

def summarize_first_round():
    df = pd.read_parquet(REPLICATION_PATH)
    first = df.assign(c=df.history.map(lambda h: h[0].split("You ")[1][0] == "C"))
    print(first.groupby(["gender", "memory"]).c.agg(["mean", "count"]).round(3).to_string())

def run_all_summaries():
    summarize_first_round()
    summarize_rates()
    summarize_agent_profiles()

if __name__ == "__main__":
    run_all_summaries() # Experiment: run_replication_cases(), it needs the API key
