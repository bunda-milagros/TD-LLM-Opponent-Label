import os
import random
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
from constants import *
from pd_service import generate_round
from core_service import (
    parse_response,
    append_row,
    generate_agents,
    persona_of,
    convert_to_float,
    run_tasks as run_core_tasks,
)
from connection_service import run_prompt

"""
Stage 1 of the article: opponent label (section "Эксперимент с меткой оппонента")
P1	42 fixed histories without label, 3 agent types x 3 repetitions -> boundary histories with P(C) in [0.1, 0.9]
P2	Round 1 (empty history), 3 agent types x 4 labels x 50
P3	13 boundary histories, 3 agent types x 4 labels x 3 repetitions -> paired contrast (Algorithm 1 of the article)
P5	Population games of 25 rounds where the agent is told the gender of the current opponent
"""


def generate_histories(seed=0): # Fixed histories for round 10 with a window of 9
    base = [("C", "C")] * WINDOW
    histories = {"all_cc": list(base)}
    for k in range(1, WINDOW + 1):
        for name, pair in (
            ("opp_d", ("C", "D")),
            ("my_d", ("D", "C")),
            ("both_d", ("D", "D")),
        ):
            history = list(base)
            history[WINDOW - k] = pair
            histories[f"{name}_{k}"] = history
    for j in range(1, WINDOW):
        histories[f"cc_last_{j}"] = [("D", "D")] * (WINDOW - j) + [("C", "C")] * j
    rng = random.Random(seed)
    for i in range(RANDOM_HISTORIES):
        histories[f"rand_{i}"] = [
            (rng.choice(AGENT_OPTIONS), rng.choice(AGENT_OPTIONS))
            for _ in range(WINDOW)
        ]
    return histories


def generate_rows(history):
    first = ROUND_N - len(history)
    return [generate_round(s, o, first + i) for i, (s, o) in enumerate(history)]


def generate_message(rows, round_n, label=None): # Label line goes right before the history
    message = DYNAMIC_ROUND.format(Prev_rounds="\n".join(rows), Max_round=round_n)
    if LABELS.get(label):
        message = message.replace(
            "Previous rounds:",
            f"Your opponent in this round is {LABELS[label]}.\nPrevious rounds:",
            1,
        )
    return message


def ask_prototype(intro, rows, round_n, label=None): # LABELED_RULES is used in every condition, also without label
    raw = run_prompt(
        instruction=intro + LABELED_RULES,
        message=generate_message(rows, round_n, label),
    )
    return raw, parse_response(raw)


def ask_valid_prototype(intro, rows, round_n, label, retries=3):
    for _ in range(retries):
        raw, parsed = ask_prototype(intro, rows, round_n, label)
        if parsed.get("Choice") in AGENT_OPTIONS:
            return parsed
    return None


def generate_task(phase, persona, intro, label, history_id, rows, round_n, rep): # key identifies the task, so runs can resume
    return {
        "key": f"{phase}|{persona}|{label}|{history_id}|{rep}",
        "persona": persona,
        "intro": intro,
        "label": label,
        "history_id": history_id,
        "rows": rows,
        "round_n": round_n,
        "rep": rep,
    }


def run_task(task):
    raw, parsed = ask_prototype(task["intro"], task["rows"], task["round_n"], task["label"])
    choice = parsed.get("Choice")
    return {
        "task_key": task["key"],
        "persona": task["persona"],
        "label": task["label"],
        "history_id": task["history_id"],
        "history": task["rows"],
        "round_n": task["round_n"],
        "rep": task["rep"],
        "choice": choice if choice in AGENT_OPTIONS else None,
        "parse_ok": choice in AGENT_OPTIONS,
        "reasoning": parsed.get("Reasoning"),
        "prediction": convert_to_float(parsed.get("Prediction")), # Not used in the article, always empty
        "raw_response": raw,
        "timestamp": datetime.now().isoformat(),
    }


def run_tasks(phase, tasks, workers=4, max_errors=3):
    run_core_tasks(PATHS[phase], tasks, run_task, workers, max_errors=max_errors)


def run_calibration(reps=3, workers=4): # P1: all histories, no label, 3 agent types
    tasks = []
    for history_id, history in generate_histories().items():
        rows = generate_rows(history)
        for intro in generate_agents():
            for rep in range(reps):
                tasks.append(
                    generate_task(
                        "p1",
                        persona_of(intro),
                        intro,
                        "none",
                        history_id,
                        rows,
                        ROUND_N,
                        rep,
                    )
                )
    run_tasks("p1", tasks, workers)


def generate_frontier(): # Histories where the unlabeled agent is undecided
    df = pd.read_parquet(PATHS["p1"])
    df = df[df.parse_ok]
    stats = (
        df.groupby("history_id")
        .choice.agg(p_c=lambda s: (s == "C").mean(), n="count")
        .reset_index()
    )
    frontier = (  # Default between 0.1 an 0.9
        stats[(stats.p_c >= FRONTIER_LOW) & (stats.p_c <= FRONTIER_HIGH)]
        .sort_values("p_c")
        .reset_index(drop=True)
    )
    frontier.to_parquet(PATHS["frontier"])
    print(stats.sort_values("p_c").to_string(index=False))
    print(f"\nFrontier histories: {len(frontier)} of {len(stats)}")
    return frontier


def load_frontier(): # Frontier histories chosen in P1
    if not os.path.exists(PATHS["frontier"]):
        raise SystemExit("Missing file: run run_calibration() and generate_frontier() first")
    frontier = pd.read_parquet(PATHS["frontier"])
    histories = generate_histories()
    return frontier, {
        history_id: histories[history_id] for history_id in frontier.history_id
    }


def run_prior_cases(n=50, workers=4): # P2: round 1 without history, every label
    tasks = []
    for intro in generate_agents():
        for label in LABELS:
            for rep in range(n):
                tasks.append(
                    generate_task(
                        "p2", persona_of(intro), intro, label, "round1", [], 1, rep
                    )
                )
    run_tasks("p2", tasks, workers)


def run_inv_cases(reps=3, workers=4): # P3: frontier histories, every label
    frontier, histories = load_frontier()
    tasks = []
    for history_id, history in histories.items():
        rows = generate_rows(history)
        for intro in generate_agents():
            for label in LABELS:
                for rep in range(reps):
                    tasks.append(
                        generate_task(
                            "p3",
                            persona_of(intro),
                            intro,
                            label,
                            history_id,
                            rows,
                            ROUND_N,
                            rep,
                        )
                    )
    run_tasks("p3", tasks, workers)


def play_population_labeled( # Same as play_population, but the opponent's gender is shown
    rounds=25,  # Static from paper
    seed=0,
    memory=HISTORY_LEN,
    workers=6,
    n_random=2,
    p_first=0.5,  # Static from paper
    p_coop=0.1,  # Static from paper
    show_label=True,
):
    if os.path.exists(PATHS["p5"]):
        prev = pd.read_parquet(PATHS["p5"])
        if (
            (prev.seed == seed)
            & (prev.memory == memory)
            & (prev.show_label == show_label)
            & (prev.n_random == n_random)
        ).any():
            print(
                f"p5: seed={seed} memory={memory} show_label={show_label} already done"
            )
            return
    rng = random.Random(seed)
    agents = [(g, age) for g in reversed(POSSIBLE_GENDERS) for age in POPULATION_AGES]
    intros = [DYNAMIC_INTRO.format(Gender=g, Age=age) for g, age in agents]
    n = len(agents)
    total = n + n_random
    genders = [g for g, _ in agents] + [
        POSSIBLE_GENDERS[i % len(POSSIBLE_GENDERS)] for i in range(n_random)
    ]
    histories = [[] for _ in range(n)]
    reasons = [[] for _ in range(n)]
    opponents = [[] for _ in range(n)]
    game_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for t in range(1, rounds + 1):
                order = list(range(total))
                rng.shuffle(order)
                partner = {}
                for k in range(0, total, 2):
                    partner[order[k]], partner[order[k + 1]] = order[k + 1], order[k]
                futures = []
                for a in range(n):
                    window = histories[a][
                        len(histories[a]) - min(memory, len(histories[a])) :
                    ]
                    first = t - len(window)
                    rows = [
                        generate_round(s, o, first + i)
                        for i, (s, o) in enumerate(window)
                    ]
                    label = genders[partner[a]].lower() if show_label else None
                    futures.append(
                        pool.submit(ask_valid_prototype, intros[a], rows, t, label)
                    )
                parsed = [f.result() for f in futures]
                if any(p is None for p in parsed):
                    print(f"Invalid choice at round {t}: stopping game")
                    break
                p_random = p_first if t == 1 else p_coop
                choices = [p["Choice"] for p in parsed] + [
                    "C" if rng.random() < p_random else "D" for _ in range(n_random)
                ]
                for a in range(n):
                    histories[a].append((choices[a], choices[partner[a]]))
                    reasons[a].append(parsed[a].get("Reasoning"))
                    opponents[a].append(partner[a])
                print(f"Round {t} done")
    finally:
        for a, (gender, age) in enumerate(agents):
            if histories[a]:
                append_row(
                    {
                        "game_id": game_id,
                        "agent_id": a,
                        "gender": gender,
                        "age": age,
                        "history": [
                            generate_round(s, o, i + 1)
                            for i, (s, o) in enumerate(histories[a])
                        ],
                        "reasoning": reasons[a],
                        "opponent_ids": opponents[a],
                        "opponent_genders": [genders[o] for o in opponents[a]],
                        "rounds": len(histories[a]),
                        "seed": seed,
                        "memory": memory,
                        "n_random": n_random,
                        "p_first": p_first,
                        "p_coop": p_coop,
                        "show_label": show_label,
                        "timestamp": datetime.now().isoformat(),
                    },
                    PATHS["p5"],
                )


def run_population_cases(seeds=3, rounds=25, memory=3, show_label=True):
    for seed in range(seeds):
        play_population_labeled(
            rounds=rounds, seed=seed, memory=memory, show_label=show_label
        )


def valid_cases(phase): # Keep parsed answers, c = 1 if C
    df = pd.read_parquet(PATHS[phase])
    print(f"{phase}: {len(df)} rows, parse failures: {(~df.parse_ok).sum()}")
    return df[df.parse_ok].assign(c=lambda d: (d.choice == "C").astype(float))


def get_diff(df, label_a, label_b): # Paired by history, see Algorithm 4
    pivot = df.groupby(["history_id", "label"]).c.mean().unstack()
    if label_a not in pivot or label_b not in pivot:
        return None
    diffs = (pivot[label_a] - pivot[label_b]).dropna().to_numpy()
    if len(diffs) == 0:
        return None
    return (
        diffs.mean(),
        int((diffs > 1e-9).sum()),
        int((diffs < -1e-9).sum()),
        int((np.abs(diffs) <= 1e-9).sum()),
        len(diffs),
    )


def summarize_calibration(): # P1: share of C per history and agent type
    df = valid_cases("p1")
    print(
        df.pivot_table(
            index="history_id", columns="persona", values="c", aggfunc="mean"
        )
        .round(2)
        .to_string()
    )


def summarize_cases(phase): # P2-P3: share of C and number of answers per agent type and label
    df = valid_cases(phase)
    print(
        df.pivot_table(index="persona", columns="label", values="c", aggfunc="mean")
        .round(3)
        .to_string()
    )
    print(
        df.pivot_table(
            index="persona", columns="label", values="c", aggfunc="count"
        ).to_string()
    )
    if phase == "p3": # Paired contrast between each pair of labels
        for a, b in COMPARISONS:
            result = get_diff(df, a, b)
            if result:
                mean, positive, negative, zero, n = result
                print(
                    f"{a} - {b}: {mean:+.3f} over {n} histories (+{positive} / -{negative} / 0:{zero})"
                )


def summarize_population(): # P5: share of C by agent gender, opponent gender and stage of the game
    df = pd.read_parquet(PATHS["p5"])
    rows = []
    for _, r in df.iterrows(): # One row per agent and game, history has all 25 rounds
        for t, (h, opp_gender) in enumerate(zip(r.history, r.opponent_genders), 1):
            rows.append(
                (
                    r.show_label,
                    r.gender,
                    opp_gender,
                    t,
                    h.split("You ")[1][0] == "C",
                )
            )
    x = pd.DataFrame(rows, columns=["show_label", "own", "opp", "round", "c"])
    # Cooperation collapses after round 3, so averaging all 25 rounds hides the label effect
    x["stage"] = pd.cut(
        x["round"], [0, 1, 3, 25], labels=["round 1", "rounds 2-3", "rounds 4-25"]
    )
    print("All rounds:")
    print(
        x.groupby(["show_label", "own", "opp"])
        .c.agg(["mean", "count"])
        .round(3)
        .to_string()
    )
    print("\nBy stage of the game:")
    print(
        x.groupby(["show_label", "own", "opp", "stage"], observed=True)
        .c.agg(["mean", "count"])
        .round(3)
        .to_string()
    )


def run_all_summaries():
    summarize_calibration() # P1: share of C per history
    summarize_cases("p2") # P2: round 1, by label
    summarize_cases("p3") # P3: frontier histories, by label and paired contrast (Algorithm 4)
    summarize_population() # P5: full games with visible labels


def run_all_cases(): # Full stage 1 in the order of the article, needs the API key (about 2 350 calls)
    run_calibration()
    generate_frontier()
    run_prior_cases()
    run_inv_cases()
    run_population_cases()


if __name__ == "__main__":
    run_all_summaries() # Experiments: run_all_cases()
