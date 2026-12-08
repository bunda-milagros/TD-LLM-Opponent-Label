from constants import *
from connection_service import run_prompt
from core_service import parse_response

# Building blocks shared by every experiment: one round line and one validated call to the agent


def generate_round(self_value, opp_value, round_n): # Round line exactly as the agent sees it
    return f"Round {round_n}: You {self_value}, Opponent {opp_value}"


def ask_agent(intro, rows, round_n): # Persona + rules of the base article, then the visible history
    message = DYNAMIC_ROUND.format(Prev_rounds="\n".join(rows), Max_round=round_n)
    return parse_response(run_prompt(instruction=intro + PROMPT_RULES, message=message))


def ask_valid_agent(intro, rows, round_n, retries=3): # Answers that are not valid JSON with C or D are asked again
    for _ in range(retries):
        parsed = ask_agent(intro, rows, round_n)
        if parsed.get("Choice") in AGENT_OPTIONS:
            return parsed
    return None
