import json
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"


def _load_json(filename: str, default=None):
    path = DATA_DIR / filename
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))

_movies_raw = _load_json("by_release_date.json")

movies = pd.DataFrame(_movies_raw)
movies["Year"] = pd.to_numeric(movies["Year"], errors="coerce").astype("Int64")
movies["MyRating"] = pd.to_numeric(movies["SelfRating"], errors="coerce")  # "Not Rated" -> NaN
movies["IsLiked"] = movies["Liked"].eq("Yes")

for col in ("Runtime", "AvgRating", "FiveStars", "Watches", "Likes", "nRatings"):
    movies[col] = pd.to_numeric(movies[col], errors="coerce")

FAVOURITES = _load_json("favourites.json", [])
LIKES = _load_json("likes.json", [])
STATS_AGENT = _load_json("stats_agent.json", {})