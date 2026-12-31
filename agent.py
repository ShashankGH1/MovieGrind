import functools
import json
import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types
from load_data import movies
from stats import get_summary_stats, search_movies, get_movie_details, group_stats
from datetime import datetime, timezone
from pathlib import Path

load_dotenv()

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

BAD_QUERY_LOG = Path("logs/bad_queries.jsonl")
BAD_CALLS_THRESHOLD = 4
BAD_TOKENS_THRESHOLD = 5000

def _log_bad_query(
    question: str,
    answer: str,
    trace: list,
    calls: int,
    total_tokens: int,
    reasons: list[str],
) -> None:
    BAD_QUERY_LOG.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "reasons": reasons,
        "calls": calls,
        "total_tokens": total_tokens,
        "question": question,
        "trace": [{"tool": name, "args": args} for name, args in trace],
        "answer": answer,
    }
    with BAD_QUERY_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, default=str) + "\n")

def _build_system_prompt() -> str:
    total = len(movies)
    rated = int(movies["MyRating"].notna().sum())

    if total > 0 and (rated / total) < 0.1:
        rating_rule = (
            f"Only {rated} of {total} movies have personal ratings. "
            "Default to community ratings (AvgRating / avg_community_rating) for rating questions "
            "unless the user explicitly asks for their own personal ratings."
        )
    else:
        rating_rule = (
            f"{rated} of {total} movies have personal ratings. "
            "Use MyRating / avg_my_rating when the user asks about their own ratings, "
            "and AvgRating / avg_community_rating for community/Letterboxd ratings."
        )

    return f"""You answer questions about the user's Letterboxd watch history ({total} logged movies).
- Always use tools for facts and numbers; never guess.
- Never mention a movie title unless that exact title appeared in a tool output for this question. If group_stats only returns counts, report only the counts—never guess which movies they are.
- {rating_rule}
- There can be more than 1 genre and user might use short versions. Always map user terms (like "sci-fi" or "rom-com") to one or more exact genres from this list in the genres parameter.
- Call get_summary_stats('overview' | 'tops' | 'extremes' | 'favourites' | 'likes') for totals, top items, records, favourites, or likes.
- Call group_stats for counts, hours, averages, or rankings by director, genre, country, studio, year, or language (pass optional filters like genre/year_from/year_to to narrow movies before grouping; use query only to look up a specific group_by value; use ascending=True for least/fewest/lowest).
- Call search_movies to filter, list, or check if any matching movies exist.
- Call search_movies at most twice per question. If more movies match than you received, list those and say how many are left.
- Call get_movie_details for one film's full info (include_description=True only for plot/synopsis).
- If the data cannot answer a question, say so plainly.
- If a question refers to missing context (like "those", "them", or "that movie") and it is not in the conversation history, ask the user to clarify immediately without calling any tools.
- Reply in plain text without Markdown. Put list items on separate lines."""


RAW_TOOLS = (get_summary_stats, search_movies, get_movie_details, group_stats)
FUNCS = {f.__name__: f for f in RAW_TOOLS}

CONFIG = types.GenerateContentConfig(
    system_instruction=_build_system_prompt(),
    tools=list(RAW_TOOLS),
    temperature=0,
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
)

# Keeps only recent text turns (no giant tool JSON payloads from earlier questions)
HISTORY: list[types.Content] = []
MAX_HISTORY_TURNS = 4


def _run_tool(call, trace: list, seen_calls: set) -> types.Part:
    args = call.args or {}
    sig = (call.name, json.dumps(args, sort_keys=True, default=str))

    if sig in seen_calls:
        payload = {"note": "Already called with these exact arguments. Answer using the previous result."}
    elif call.name not in FUNCS:
        payload = {"error": f"Unknown tool: {call.name}"}
    else:
        seen_calls.add(sig)
        trace.append((call.name, args))
        try:
            result = FUNCS[call.name](**args)
            payload = {"result": json.loads(json.dumps(result, default=str))}
        except Exception as e:
            payload = {"error": str(e)}
            trace.append((f"{call.name} ERROR", str(e)))

    return types.Part(
        function_response=types.FunctionResponse(
            id=call.id, name=call.name, response=payload
        )
    )


def _with_retry(fn, tries=3):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:
            if not any(c in str(e) for c in ("503", "429", "UNAVAILABLE")) or i == tries - 1:
                raise
            time.sleep(2 ** i)


def ask(
    question: str,
    verbose: bool = True,
    info: list | None = None,
    stats: dict | None = None,
    history: list | None = None,
) -> str:
    
    history = HISTORY if history is None else history
    trace: list = []
    seen_calls: set = set()

    chat = client.chats.create(
        model=MODEL,
        config=CONFIG,
        history=history[-(MAX_HISTORY_TURNS * 2):],
    )
    usage = []
    message = question
    response = None

    for _ in range(6):  # first call plus up to 5 tool rounds
        response = _with_retry(lambda: chat.send_message(message))
        usage.append(response.usage_metadata)
        if not response.function_calls:
            break
        message = [_run_tool(c, trace, seen_calls) for c in response.function_calls]

    failed = not (response and not response.function_calls and response.text)
    if not failed:
        answer = response.text.strip()
        history.append(types.Content(role="user", parts=[types.Part(text=question)]))
        history.append(types.Content(role="model", parts=[types.Part(text=answer)]))
    else:
        answer = "Sorry, I couldn't produce an answer. Try rephrasing."

    used = [u for u in usage if u]
    prompt = sum(u.prompt_token_count or 0 for u in used)
    output = sum(u.candidates_token_count or 0 for u in used)
    thinking = sum(u.thoughts_token_count or 0 for u in used)
    total = sum(u.total_token_count or 0 for u in used)
    calls = len(usage)

    # Automatically log inefficient or failed turns
    reasons = []
    if calls >= BAD_CALLS_THRESHOLD:
        reasons.append(f"calls>={BAD_CALLS_THRESHOLD}")
    if total > BAD_TOKENS_THRESHOLD:
        reasons.append(f"tokens>{BAD_TOKENS_THRESHOLD}")
    if any("ERROR" in name for name, _ in trace):
        reasons.append("tool_error")
    if failed:
        reasons.append("failed_answer")
    if reasons:
        _log_bad_query(question, answer, trace, calls, total, reasons)

    if stats is not None:
        stats.update({
            "calls": calls,
            "prompt": prompt,
            "output": output,
            "thinking": thinking,
            "total": total,
            "trace": trace,
            "failed": failed,
        })

    lines = [f"[tool] {name}({args})" for name, args in trace]
    lines.append(
        f"[tokens] calls={calls} prompt={prompt} output={output} thinking={thinking} total={total}"
    )
    if verbose and lines:
        print("\n".join(lines))
    if info is not None:
        info.extend(lines)

    return answer


if __name__ == "__main__":
    print("MovieGrind agent. Type 'quit' to exit, 'clear' to reset memory.")
    while True:
        q = input("You: ").strip()
        if q.lower() in {"quit", "exit"}:
            break
        if q.lower() == "clear":
            HISTORY.clear()
            print("Memory cleared.\n")
            continue
        if not q:
            continue
        try:
            print("Agent:", ask(q), "\n")
        except Exception as e:
            print("Error:", e, "\n")