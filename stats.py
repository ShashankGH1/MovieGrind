import json
import pandas as pd
from load_data import movies, FAVOURITES, LIKES, STATS_AGENT

LIST_COLS = {
    "director": "Directors",
    "genre": "Genres",
    "country": "Countries",
    "studio": "Studios",
}

SLIM_COLS = ["Name", "Year", "Directors", "Genres", "Runtime", "MyRating", "IsLiked", "AvgRating"]
SORTABLE_COLS = {
    "Name", "Year", "Runtime", "MyRating", "AvgRating",
    "Watches", "Likes", "nRatings", "FiveStars",
}
MAX_LIMIT = 25


def _has(series: pd.Series, value: str) -> pd.Series:
    v = value.lower()
    return series.apply(
        lambda items: isinstance(items, list) and any(v in str(i).lower() for i in items)
    )


def _records(df: pd.DataFrame) -> list[dict]:
    """Convert DataFrame to pure JSON-safe Python dicts (NaN -> None)."""
    return json.loads(df.to_json(orient="records"))


def _slim_list(items: list[dict]) -> list[dict]:
    return [
        {
            "Name": m.get("Name"),
            "Year": m.get("Year"),
            "Directors": m.get("Directors"),
            "SelfRating": m.get("SelfRating"),
        }
        for m in items
    ]


def _filter_df(
    df: pd.DataFrame,
    name: str | None = None,
    director: str | None = None,
    genres: list[str] | None = None,
    country: str | None = None,
    studio: str | None = None,
    language: str | None = None,
    year_from: int | None = None,
    year_to: int | None = None,
    min_my_rating: float | None = None,
    min_avg_rating: float | None = None,
    max_avg_rating: float | None = None,
    liked: bool | None = None,
) -> pd.DataFrame:
    if name:
        df = df[df["Name"].str.contains(name, case=False, na=False, regex=False)]
    if director:
        df = df[_has(df["Directors"], director)]
    if genres:
        if isinstance(genres, str):
            genres = [genres]
        for g in genres:
            g = str(g).strip()
            if g:
                df = df[_has(df["Genres"], g)]
    if country:
        df = df[_has(df["Countries"], country)]
    if studio:
        df = df[_has(df["Studios"], studio)]
    if language:
        df = df[df["Language"].str.contains(language, case=False, na=False, regex=False)]
    if year_from is not None:
        df = df[df["Year"] >= year_from]
    if year_to is not None:
        df = df[df["Year"] <= year_to]
    if min_my_rating is not None:
        df = df[df["MyRating"] >= min_my_rating]
    if min_avg_rating is not None:
        df = df[df["AvgRating"] >= min_avg_rating]
    if max_avg_rating is not None:
        df = df[df["AvgRating"] <= max_avg_rating]
    if liked is not None:
        df = df[df["IsLiked"] == liked]
    return df


# ---------- Tools exposed to the agent ----------

def get_summary_stats(section: str = "overview") -> dict:
    """Get precomputed user stats.
    section must be one of:
    - 'overview': totals and averages
    - 'tops': most-watched director, studio, genre, country
    - 'extremes': longest/shortest runtime, highest/lowest community rating, and most/fewest Letterboxd watches, likes, ratings, and 5-star ratings
    - 'favourites': user's favourite movies
    - 'likes': user's liked movies"""
    if section == "favourites":
        return {"count": len(FAVOURITES), "favourites": _slim_list(FAVOURITES)}
    if section == "likes":
        return {"count": len(LIKES), "likes": _slim_list(LIKES)}
    if section in STATS_AGENT:
        return STATS_AGENT[section]
    return {"error": "section must be one of: overview, tops, extremes, favourites, likes"}


def search_movies(
    name: str | None = None,
    director: str | None = None,
    genres: list[str] | None = None,
    country: str | None = None,
    studio: str | None = None,
    language: str | None = None,
    year_from: int | None = None,
    year_to: int | None = None,
    min_my_rating: float | None = None,
    min_avg_rating: float | None = None,
    max_avg_rating: float | None = None,
    liked: bool | None = None,
    sort_by: str = "AvgRating",
    ascending: bool = False,
    limit: int = 5,
) -> dict:
    """Filter and sort watched movies. All filters are optional and combined.
    genres: list of genres that must ALL match (e.g. ['Adventure', 'Fantasy']).
    min_avg_rating / max_avg_rating filter by community AvgRating (inclusive; for strictly above 4.0 use 4.01, for strictly below 4.0 use 3.99).
    sort_by: AvgRating, MyRating, Year, Runtime, Watches, Likes, nRatings, FiveStars, Name.
    Returns total_matches and up to 25 slim movie records."""
    df = _filter_df(
        movies,
        name=name,
        director=director,
        genres=genres,
        country=country,
        studio=studio,
        language=language,
        year_from=year_from,
        year_to=year_to,
        min_my_rating=min_my_rating,
        min_avg_rating=min_avg_rating,
        max_avg_rating=max_avg_rating,
        liked=liked,
    )
    if sort_by == "MyRating":
        df = df[df["MyRating"].notna()]
    if sort_by in SORTABLE_COLS:
        df = df.sort_values(sort_by, ascending=ascending, na_position="last")

    limit = max(1, min(limit, MAX_LIMIT))
    cols = SLIM_COLS if sort_by in SLIM_COLS else SLIM_COLS + [sort_by]
    return {
        "total_matches": int(len(df)),
        "showing": int(min(len(df), limit)),
        "movies": _records(df.head(limit)[cols]),
    }


def get_movie_details(name: str, include_description: bool = False) -> dict:
    """Get full details for one watched movie.
    Set include_description=True only when asked about plot or synopsis."""
    exact = movies[movies["Name"].str.lower() == name.strip().lower()]
    matches = exact if not exact.empty else movies[
        movies["Name"].str.contains(name, case=False, na=False, regex=False)
    ]
    if matches.empty:
        return {"error": f"No watched movie matching '{name}'."}

    row = _records(matches.head(1))[0]
    if not include_description:
        row.pop("Synopsis", None)
        row.pop("Description", None)
    if len(matches) > 1:
        row["other_matches"] = matches["Name"].iloc[1:6].tolist()
    return row

GROUP_ALIASES = {
    "directors": "director",
    "genres": "genre",
    "countries": "country",
    "studios": "studio",
    "years": "year",
    "languages": "language",
}
def group_stats(
    group_by: str,
    query: str | None = None,
    metric: str = "count",
    ascending: bool = False,
    limit: int = 10,
    director: str | None = None,
    genres: list[str] | None = None,
    country: str | None = None,
    studio: str | None = None,
    language: str | None = None,
    year_from: int | None = None,
    year_to: int | None = None,
    min_my_rating: float | None = None,
    min_avg_rating: float | None = None,
    max_avg_rating: float | None = None,
    liked: bool | None = None,
) -> dict:
    """Aggregate movies by director, genre, country, studio, year, or language.
    Optional filters (director, genres, country, studio, language, year_from, year_to, min_my_rating, min_avg_rating, max_avg_rating, liked) narrow the movies BEFORE grouping.
    genres: list of genres that must ALL match (e.g. ['Romance', 'Comedy']).
    min_avg_rating / max_avg_rating filter by community AvgRating (inclusive; for strictly above 4.0 use 4.01, for strictly below 4.0 use 3.99).
    query matches only the group_by column itself (e.g. group_by='director', query='Nolan').
    metric: count, total_hours, avg_my_rating, avg_community_rating, liked_count.
    Set ascending=True for lowest/fewest/least. Ties at the cutoff are automatically included."""
    df = _filter_df(
        movies,
        director=director,
        genres=genres,
        country=country,
        studio=studio,
        language=language,
        year_from=year_from,
        year_to=year_to,
        min_my_rating=min_my_rating,
        min_avg_rating=min_avg_rating,
        max_avg_rating=max_avg_rating,
        liked=liked,
    )
    if df.empty:
        return {"error": "No movies matched those filters."}
    
    group_by = GROUP_ALIASES.get(group_by.strip().lower(), group_by.strip().lower())
    if group_by in LIST_COLS:
        key = LIST_COLS[group_by]
        df = df.explode(key)
    elif group_by in ("year", "language"):
        key = group_by.capitalize()
    else:
        return {"error": "group_by must be director, genre, country, studio, year, or language"}

    if query:
        df = df[df[key].astype(str).str.contains(query, case=False, na=False, regex=False)]
        if df.empty:
            return {"error": f"No {group_by} matching '{query}'."}

    g = df.groupby(key, dropna=True)
    out = pd.DataFrame({
        "count": g.size(),
        "total_hours": (g["Runtime"].sum() / 60).round(1),
        "avg_my_rating": g["MyRating"].mean().round(2),
        "avg_community_rating": g["AvgRating"].mean().round(2),
        "liked_count": g["IsLiked"].sum().astype(int),
    })
    if query:
        out["movies"] = g["Name"].apply(lambda s: s.tolist()[:10])
    if metric not in out.columns:
        return {"error": f"metric must be one of {list(out.columns)}"}

    out = out.dropna(subset=[metric]).sort_values(metric, ascending=ascending)
    total_groups = int(len(out))
    limit = max(1, min(limit, MAX_LIMIT))

    if total_groups > 0:
        cutoff = out[metric].iloc[min(limit, total_groups) - 1]
        shown = out[out[metric] <= cutoff] if ascending else out[out[metric] >= cutoff]
        shown = shown.head(MAX_LIMIT)
    else:
        shown = out

    return {
        "total_groups": total_groups,
        "showing": int(len(shown)),
        "groups": _records(shown.reset_index()),
    }