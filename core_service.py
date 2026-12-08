import os
import re
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
from constants import *

def parse_response(response): #Prompt already explicits expected format
    response = response or ""
    match = re.search(r"\{.*\}", response, re.DOTALL)
    try:
        return json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        return {}

def append_row(row, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df = pd.DataFrame([row])
    if os.path.exists(path):
        df = pd.concat([pd.read_parquet(path), df], ignore_index=True)
    df.to_parquet(path)
    print(f"Saved: {path} ({len(df)} rows)")

def convert_to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

def gender_of(intro):
    return next((g for g in POSSIBLE_GENDERS if intro.startswith(f"You are {g}")), None)

def persona_of(intro):
    return gender_of(intro) or "none"

def generate_agents():
    agent_list = []
    for person in POSSIBLE_GENDERS:
        agent_list.append(DYNAMIC_INTRO.format(Gender=person, Age=DEFAULT_AGE))
    agent_list.append(NO_PERSONA_INTRO)
    return agent_list

def run_tasks(path, tasks, run_task, workers=4, dry_run=False, max_errors=3): # Skips tasks already saved in path, so a run can resume
    done = set(pd.read_parquet(path).task_key) if os.path.exists(path) else set()
    pending = [t for t in tasks if t["key"] not in done]
    print(f"{os.path.basename(path)}: {len(tasks)} tasks, {len(done)} done, {len(pending)} pending")
    if dry_run or not pending:
        return
    errors = 0
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        futures = [pool.submit(run_task, t) for t in pending]
        for future in as_completed(futures):
            try:
                append_row(future.result(), path)
            except Exception as e:
                errors += 1
                print(f"Error: {e}")
                if errors >= max_errors:
                    print("Too many errors, stopping phase")
                    break
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
