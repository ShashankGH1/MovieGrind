from flask import Flask, jsonify, render_template, request, session
import pandas as pd
import json
import math
import papermill as pm
from threading import Lock, Thread
from agent import ask, HISTORY
import time
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from werkzeug.middleware.proxy_fix import ProxyFix
import os
import secrets
import uuid
from pathlib import Path
import re

DATA = Path(__file__).parent / "data"

app = Flask(__name__)

app.secret_key = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1)   # get the visitor's IP behind Render
limiter = Limiter(get_remote_address, app=app)

chat_lock = Lock()
SESSIONS = {}          # visitor id -> chat history
MAX_SESSIONS = 500
def visitor_history():
    sid = session.setdefault("sid", uuid.uuid4().hex)
    if sid not in SESSIONS and len(SESSIONS) >= MAX_SESSIONS:
        SESSIONS.pop(next(iter(SESSIONS)))       # drop the oldest
    return SESSIONS.setdefault(sid, [])

@app.template_filter("num")
def num(value, decimals=0):
    """Format numbers with commas; show a dash for missing values."""
    if value is None:
        return "-"
    return f"{value:,.{decimals}f}"

DEFAULT_SORT = "Year"
PER_PAGE=20
USERNAME = "ralyken"

SORTS = {                                # URL value -> (column, ascending)
    "Name":      ("Name", True),
    "Year":      ("Year", False),        # newest release first
    "AvgRating": ("AvgRating", False),   # highest first
}

def current_username():
    """Whose data is on disk right now."""
    try:
        with open(DATA / "stats.json", encoding="utf-8") as f:
            return json.load(f).get("username", USERNAME)
    except (OSError, ValueError):
        return USERNAME

@app.context_processor
def inject_loaded_username():
    return {"loaded_username": current_username()}

def to_records(df):
    return df.astype(object).where(df.notna(), None).to_dict("records")

@app.route("/")
def home_page():
    title="MovieGrind"
    return render_template(
        "home.html",
        title=title,
        username=current_username()
    )

@app.route("/list")
def list_page():
    title="All Movies"
    df=pd.read_json(DATA / "by_release_date.json")

    q = request.args.get("q", "").strip()
    if q:
        df = df[df["Name"].str.contains(q, case=False, na=False, regex=False)]

    key = request.args.get("sort", DEFAULT_SORT)
    if key not in SORTS:
        key = DEFAULT_SORT
    col, asc = SORTS[key]
    order = request.args.get("order")
    is_string = pd.api.types.is_string_dtype(df[col])
    if order not in ("asc", "desc"):
        order = "asc" if asc else "desc"
    df = df.sort_values(col, ascending=(order=="asc"), na_position="last",key=(lambda s: s.str.lower()) if is_string else None)

    total_pages = max(1, math.ceil(len(df) / PER_PAGE))
    page = request.args.get("page", 1, type=int)
    page = max(1, min(page, total_pages))
    start = (page - 1) * PER_PAGE
    page_df = df.iloc[start:start + PER_PAGE]
    
    return render_template(
        "list.html",
        title=title,
        df=to_records(page_df),
        username=current_username(),
        page=page,
        total_pages=total_pages,
        sort=key,
        order=order,
        q=q,
    )

@app.route("/stats")
def stats_page():
    title = "Statistics"
    with open(DATA / "stats.json", encoding="utf-8") as f:
        stats = json.load(f)
    print(list(stats.keys())[:8])      # what the page really gets
    return render_template("stats.html", title=title, **stats)

@app.route("/favourites")
def fav_page():
    title="Favourites"
    df=pd.read_json(DATA / "favourites.json")
    df_table=df.to_dict(orient='records')
    return render_template(
        "favourites.html",
        title=title,
        df=df_table,
        username=current_username()
    )

@app.route("/likes")
def likes_page():
    title="Likes"
    df=pd.read_json(DATA / "likes.json")
    df_table=df.to_dict(orient='records')
    return render_template(
        "likes.html",
        title=title,
        df=df_table,
        username=USERNAME
    )

chat_lock = Lock()   # ask() shares HISTORY, TRACE and SEEN_CALLS

@app.post("/api/chat")
@limiter.limit("5 per minute")
@limiter.limit("200 per day", key_func=lambda: "everyone")
def api_chat():
    msg = (request.get_json(silent=True) or {}).get("message", "").strip()
    if not msg or len(msg) > 500:
        return jsonify(reply="Type a question under 500 characters."), 400
    info = []
    try:
        with chat_lock:
            history = visitor_history()
            reply = ask(msg, verbose=app.debug, info=info, history=history)
            del history[:-8]
    except Exception:
        app.logger.exception("Chat failed")
        return jsonify(reply="I couldn't get an answer. Try again."), 502
    return jsonify(reply=reply, info="\n".join(info))

@app.post("/api/chat/reset")
def reset_chat():
    with chat_lock:
        visitor_history().clear()
    return "", 204

@app.errorhandler(429)
def too_many(e):
    return jsonify(reply="Chat limit reached. Please try again later.",
                   message="Limit reached. Please try again later."), 429

refresh_lock = Lock()
refresh_state = {
    "running": False,
    "status": "idle",       # "idle", "scraping", "calculating_stats", "success", "error"
    "error": None,
    "last_updated": None,
}

def _run_refresh_pipeline(username):
    try:
        # Step 1: Scrape fresh Letterboxd data
        refresh_state["status"] = "scraping"
        pm.execute_notebook(
            "complete_list_new.ipynb",              # Update to your exact scraper filename
            "scraper_output.ipynb",
            parameters={"username": username},
            kernel_name="moviesenv"
        )

        # Step 2: Recompute stats.json, stats_agent.json, directors.json, etc.
        refresh_state["status"] = "calculating_stats"
        pm.execute_notebook(
            "pandas_analysis.ipynb",                # Update to your exact stats filename
            "stats_output.ipynb",
            parameters={"username": username},
            kernel_name="moviesenv"
        )

        with chat_lock:
            SESSIONS.clear() 
        refresh_state["status"] = "success"
        refresh_state["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    except Exception as e:
        app.logger.exception("Refresh pipeline failed")
        refresh_state["status"] = "error"
        refresh_state["error"] = str(e)
    finally:
        refresh_state["running"] = False
        refresh_lock.release()

@app.post("/api/refresh")
@limiter.limit("5 per hour")
def start_refresh():
    data = request.get_json(silent=True) or {}
    target_user = str(data.get("username") or "").strip() or USERNAME
    if not re.fullmatch(r"[A-Za-z0-9_]{1,30}", target_user):
        return jsonify(message="Invalid Letterboxd username."), 400
    
    if not refresh_lock.acquire(blocking=False):
        return jsonify(message="Refresh already in progress."), 409

    refresh_state["running"] = True
    refresh_state["status"] = "scraping"
    refresh_state["error"] = None

    data = request.get_json(silent=True) or {}
    target_user = data.get("username", USERNAME).strip() or USERNAME

    thread = Thread(target=_run_refresh_pipeline, args=(target_user,), daemon=True)
    thread.start()

    return jsonify(message="Refresh started.", status="scraping"), 202

@app.get("/api/refresh/status")
def get_refresh_status():
    stats_file = DATA / "stats.json"
    data_time = stats_file.stat().st_mtime if stats_file.exists() else None
    return jsonify({**refresh_state, "data_time": data_time})

if __name__ == "__main__":
    app.run(debug=True)