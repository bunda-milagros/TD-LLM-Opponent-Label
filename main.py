"""
Entry point. Usage:
    python main.py check        reference example: examples/*.csv -> examples/output.json, compared with expected_output.json
    python main.py summaries    tables and numbers of the article from the saved results (no API calls)
    python main.py figures      figures of the article -> results/figures/
    python main.py run <stage>  new experiment runs with YandexGPT (needs YANDEX_API_KEY and YANDEX_FOLDER_ID)
                                stages: labels | journal | scripted | long
Run from the repository root.
"""
import os
import sys
import runpy


def check(): # Reference example with a known answer (all algorithms)
    from run_algorithms import run_examples
    run_examples()


def summaries(): # Every number in the "Results" section of the article comes from here
    import pd_prototype, pd_replication, pd_memory, run_algorithms
    print("=" * 20, "Stage 1: opponent label (P1-P3, P5)")
    pd_prototype.run_all_summaries()
    print("=" * 20, "Paired contrast and sign test, every agent type (Algorithm 1 of the article)")
    for player in ["Female", "Male", "none"]:
        run_algorithms.run_experiment_4(player)
    print("=" * 20, "Stage 2: game journal (alpha, gamma by memory window)")
    pd_replication.run_all_summaries()
    print("=" * 20, "Stage 2: memory 2 and joint outcome, scripted and long games")
    pd_memory.run_all_summaries()


def figures():
    os.makedirs("results/figures", exist_ok=True)
    for script in ("figures/fig_labels.py", "figures/fig_journal_structure.py"):
        runpy.run_path(script)
        print(f"Done: {script}")


def run(stage): # Runs resume: tasks already saved in the parquet file are skipped
    if stage == "labels":
        import pd_prototype
        pd_prototype.run_all_cases()
    elif stage == "journal":
        import pd_replication
        pd_replication.run_replication_cases()
    elif stage == "scripted":
        import pd_memory
        pd_memory.run_scripted_cases()
    elif stage == "long":
        import pd_memory
        pd_memory.run_long_cases()
    else:
        raise SystemExit(f"Unknown stage: {stage}. Use labels | journal | scripted | long")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__))) # Paths are relative to the repository root
    args = sys.argv[1:]
    commands = {"check": check, "summaries": summaries, "figures": figures}
    if args and args[0] in commands:
        commands[args[0]]()
    elif len(args) == 2 and args[0] == "run":
        run(args[1])
    else:
        print(__doc__)
