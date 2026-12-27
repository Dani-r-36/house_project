import ast
import re
from datetime import datetime, timezone, timedelta
import uuid
import streamlit as st
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import START, END, StateGraph
from langgraph.types import interrupt, Command
from ddgs import DDGS
from ddgs.exceptions import DDGSException
from openai import OpenAI
from typing_extensions import TypedDict
import requests
import json
import geopy.distance
from sklearn.neighbors import BallTree
import numpy as np

from itertools import islice
import pandas as pd

from house_functions import (
    get_locations, 
    filter_house_df, 
    price_distribution, 
    get_property_room_count,
    get_borough_bounding_poly,
    get_crimes_in_polygon,
    get_postcode_losas,
    crime_calcualtion,
    population_data, 
    crimes_trend,
    longitude_latitude_from_postcode,
    get_houses_postcode,
    crime_calcualtion_per_year,
    create_police_force_df,
    get_all_station_df,
    stops_to_df,
    get_tfl_data,
    sort_national_rail,
    tfl_travel_time,
    cluster_houses,
    build_green_space_query,
    green_space_clusters,
    fetch_overpass,
    air_pollution,
    transitous_travel_time,
    TRANSPORT_60_MIN,
    EFC_BASE_URL
)
from map_text import AMENITIES, BRANDS, DATA_SOURCES, prompt_key_list, resolve, build_search_items

TRANSPORT_CACHE = {}

STAGE_KEYS = {
    "free_data":       set(DATA_SOURCES),
    "specific_places": set(BRANDS) | {k for k, v in AMENITIES.items() if v["group"] == "cuisine"},
}
STAGE_KEYS["general_places"] = set(AMENITIES) - STAGE_KEYS["specific_places"]

ORDER = ["house_review_pc", "free_data", "specific_places", "general_places", "report"]

@st.cache_resource
def get_checkpointer():
    return MemorySaver(serde=JsonPlusSerializer(pickle_fallback=True))

# Configure Streamlit layout with two columns: main content and logs
st.set_page_config(layout="wide")
main_content, log_content = st.columns(2)

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "pending" not in st.session_state:
    st.session_state.pending = None
config = {"configurable": {"thread_id": st.session_state.thread_id}}

# maybe remove ---------------------------------------------------------------------
def parse_natural_language_date(query: str):
    """Converts phrases like 'last 2 week summary' into ISO 8601 timestamps."""
    now = datetime.datetime.now(datetime.timezone.utc)
    query_clean = query.lower()

    # Look for "last X week(s)"
    match = re.search(r'last\s+(\d+)\s+week', query_clean)
    if match:
        weeks_count = int(match.group(1))
        time_min = now - datetime.timedelta(weeks=weeks_count)
        return time_min.isoformat(), now.isoformat()

    # Look for a simple "last week"
    if "last week" in query_clean:
        time_min = now - datetime.timedelta(weeks=1)
        return time_min.isoformat(), now.isoformat()

    # Fallback to None if it doesn't match, letting your function use its default
    return None, None

def util_st_log(content):
    log_content.markdown(
        f"<div style='font-size:10px; overflow-y: hidden'>{content}</div>",
        unsafe_allow_html=True
    )
# -----------------------------------------------------------------------------------

log_content.title("Logs")
main_content.title("Area price finder")

# Setup API clients
client = OpenAI(
    base_url="http://localhost:8080/v1",
    api_key="mock-local-key"
)
ddgs = DDGS()

FIELD_KEYS = {"commute"}

DEFAULT_DISTANCE = 2.0
DEFAULT_COMMUTE_MINUTES = 60
# Define state structure
class State(TypedDict):
    allowed_modes: list[str] | None
    selected_destination : str | None
    applicable_transports: dict
    user_search: str
    spec: dict
    location_results: list
    matched_location: str
    df_results: list
    house_area_insight: str
    efc_data: list
    crime_information: dict
    house_analysis: str
    need_summary: bool
    iteration: int
    location: str
    area_insight: str
    # event: str




# PARSER_PROMPT = """You convert a house-hunting request into JSON.
# Reply with one JSON object only. No explanation, no markdown, no code fences.

# Fields:
# - "area": the place the user wants to live, e.g. "Merton, London". Use null if none is given.
# - "amenities": a list of strings, one per thing the user wants nearby or true of the area.
#   Each string must be copied exactly from the allowed keys below.
#   If nothing fits, use the user's own short word instead.
#   Only include what the user asked for.
# - "commute": {"to": "<place>", "max_minutes": <number>} if the user wants to commute somewhere, otherwise null.
#   If they give no time, use 60 and if not a multiple of 15, round down to a multiple of 15. Never put commuting in "amenities".
# - "property": {"epc_ratings": <list of ratings>, "min_floor_area_sqft": <number>, "max_floor_area_sqft": <number>} if the user specifies EPC or floor-area requirements, otherwise null.
#   "epc_ratings" is a list of acceptable EPC ratings, using only A, B, C, D, E, F or G.
#   "min_floor_area_sqft" is the minimum floor area in square feet, or null if no minimum is specified.
#   "max_floor_area_sqft" is the maximum floor area in square feet, or null if no maximum is specified.
# - "green": a bool, True if they want green spaces near, False if they don't want or don't specify.
# - "air": a string, 'clean' if they want low/good air pollution level, 'ok' if they want medium, okay, tolerable air quality, None if they don't specify.
# - "max_distance_miles": a number, how far the amenities may be from the house.
#   If the user states a distance, use it.
#   "walking distance" -> 0.5
#   "nearby", "close" or "local" -> 1.0
#   Nothing said -> 2.0
#   This does not apply to the commute.

# Rules:
# - A safe area, low crime or "not dodgy" -> "safe". Violent or knife crime specifically -> "violence_low".
# - A quiet or peaceful area -> "quiet". Clean air or low pollution -> "clean_air".
# - Energy efficient or cheap to heat -> "energy_efficient".
# - Schools, including "good" or "top" schools -> "school".
# - A cuisine replaces the generic word: "vietnamese restaurants" -> "vietnamese", not "restaurant".
# - Named chains use their brand key: "Morley's" -> "morleys", "Pepe's Piri Piri" -> "pepes".
# - "Bank station" or "the City" is a commute destination, never the amenity "bank".
# - EPC ratings: A is the best rating and G is the worst rating.
# - If the user requests an exact EPC rating, only include that rating in "epc_ratings".
# - If the user requests an EPC rating or better, include that rating and every better rating in "epc_ratings".
#   For example, "EPC C or above" -> ["A", "B", "C"].
# - If the user requests a range of EPC ratings, include every rating within that range.
#   For example, "EPC B to D" -> ["B", "C", "D"].
# - If no EPC rating is requested, use an empty list for "epc_ratings".
# - Floor area must always be returned in square feet, regardless of the unit used in the request. If no units provided, assume given in square feet.
# - Convert square metres to square feet using 1 square metre = 10.7639 square feet. Round the result to the nearest whole number.
# - "at least", "minimum" or "over" a specified floor area -> "min_floor_area_sqft".
# - "at most", "maximum" or "under" a specified floor area -> "max_floor_area_sqft".
# - if only value for floor area and no variable to assume max or min -> "min_floor_area_sqft".
# - If no floor-area requirement is specified, use null for both floor-area values.
# - Number of rooms returned in int, regardless of format given by request. 
# - "at least", "minimum" or "over" a specified number or rooms -> "min_rooms".
# - "at most", "maximum" or "under" a specified number or rooms -> "max_rooms".
# - if only value for number of rooms and no variable to assume max or min -> "min_rooms".
# - If the user does not request any EPC or floor-area requirements, return "property": null.
# - Always include "property" in the JSON response, even when its value is null.
# - Always include "green" in the JSON response, even when its value is null. Just default it as False.
# - Always include "air" in the JSON response, even when its value is null. Just default it as None.
# - Use lower-case JSON values: true, false, null.

# Allowed keys, by group:
# <<KEYS>>

# Example 1
# Request: I want to find a house in Croydon, London with schools, restaurants and parks nearby.
# Answer: {"area": "Croydon, London", "amenities": ["school", "restaurant", "park"], "commute": null, "property": null, "green":true, "air":null, "max_distance_miles": 1.0}

# Example 2
# Request: Looking in Merton, London for vietnamese restaurants, Pepe's Piri Piri and Morley's within 0.5 miles, good schools, and most importantly a safe area.
# Answer: {"area": "Merton, London", "amenities": ["vietnamese", "pepes", "morleys", "school", "safe"], "commute": null, "property": null, "green":false, "air":null, "max_distance_miles": 0.5}

# Example 3
# Request: Somewhere with a tube station and a gym on a quiet street.
# Answer: {"area": null, "amenities": ["tube", "gym", "quiet"], "commute": null, "property": null, "green":False, "air":None, "max_distance_miles": 2.0}

# Example 4
# Request: Clapham, London, cafes within walking distance and under 45 minutes to Canary Wharf, low pollution.
# Answer: {"area": "Clapham, London", "amenities": ["cafe", "clean_air"], "commute": {"to": "Canary Wharf", "max_minutes": 45}, "property": null, "green":false, "air":"good", "max_distance_miles": 0.5}

# Example 5
# Request: Zzzz
# Answer: {"area": null, "amenities": [], "commute": null, "property": null, "green":False, "air":None, "max_distance_miles": 2.0}

# Example 6
# Request: Merton, London, EPC C or above and at least 800 sq ft and 2 rooms.
# Answer: {"area": "Merton, London", "amenities": [], "commute": null, "property": {"epc_ratings": ["A", "B", "C"], "min_floor_area_sqft": 800, "max_floor_area_sqft": null, "min_rooms":2, "max_rooms":null }, "green":false, "air":null, "max_distance_miles": 2.0}

# Example 7
# Request: Somewhere with a tube station and a gym on a quiet street, with green spaces and good quality air.
# Answer: {"area": null, "amenities": ["tube", "gym", "quiet", "clean_air"], "commute": null, "property": null, "green":true, "air":"good", "max_distance_miles": 2.0}

# Request: <<QUERY>>
# Answer:"""


def key_list() -> str:
    """Grouped allowed keys, built from the live lookup tables."""
    groups: dict[str, list[str]] = {}
    for k, v in {**AMENITIES, **BRANDS}.items():
        groups.setdefault(v["group"], []).append(k)
    groups["data (non-search)"] = [k for k in DATA_SOURCES if k not in FIELD_KEYS]
    return "\n".join(f"{g}: {', '.join(ks)}" for g, ks in groups.items())


# def build_parser_prompt(query: str) -> str:
#     return PARSER_PROMPT.replace("<<KEYS>>", key_list()).replace("<<QUERY>>", query.strip())


# def parse_query(raw: str) -> dict:
#     """Turn the model's reply into a clean spec. Never raises; falls back to defaults."""
#     default = {"area": None, "amenities": [], "commute": None,
#                "max_distance_miles": DEFAULT_DISTANCE}
#     try:
#         data = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
#     except ValueError:
#         return default
#     if not isinstance(data, dict):
#         return default

#     amenities = []
#     for term in data.get("amenities") or []:
#         key = resolve(str(term))          # maps synonyms, drops unknown words
#         if key and key not in FIELD_KEYS and key not in amenities:
#             amenities.append(key)

#     commute = None
#     c = data.get("commute")
#     if isinstance(c, dict) and c.get("to"):
#         try:
#             minutes = int(c.get("max_minutes", DEFAULT_COMMUTE_MINUTES))
#         except (TypeError, ValueError):
#             minutes = DEFAULT_COMMUTE_MINUTES
#         commute = {"to": str(c["to"]).strip(), "max_minutes": min(max(minutes, 5), 180)}

#     try:
#         dist = float(data.get("max_distance_miles", DEFAULT_DISTANCE))
#     except (TypeError, ValueError):
#         dist = DEFAULT_DISTANCE
#     return {
#         "area": data.get("area") or None,
#         "amenities": amenities,
#         "commute": commute,
#         "property": data.get("property"),
#         "green": data.get("green"),
#         "air": data.get("air"),
#         "max_distance_miles": min(max(dist, 0.1), 10.0),
#     }

from parse_query import build_parser_prompt, parse_query

class AreaGathererAgent:
    def location_check(self, state: State, max_retries: int = 3):
        response = client.chat.completions.create(
            # model="mlx-community/gemma-4-e4b-it-4bit",

            model = "jedisct1/gemma-4-E2B-it-txt-mlx-4bit",
            # STRICTLY use only 'user' role for Gemma
            messages=[{"role": "user", "content": build_parser_prompt(state["user_search"])}],
            max_tokens=2000
        )

        message = response.choices[0].message

        raw = message.content or getattr(message, "reasoning", "") or ""

        spec = parse_query(raw)
        if hasattr(message, 'content') and message.content:
            insights = spec
            print(f"content: {insights}")
        util_st_log(f"disgested input {insights}...")
        location_query = insights["area"]
        util_st_log(f"Gathering location information for {location_query} with these amenities{spec}...")

        location_results = get_locations(location_query)
        main_content.write(f"Finding houses in {location_query}")      
        return {"allowed_modes": state["allowed_modes"], "spec":spec, "user_search":state["user_search"], "location_results": location_results, "matched_location":"", "location":location_query, "area_insight": "", "df_results": [], "house_area_insight": "", "efc_data": [], "crime_information": [], "house_analysis": "", "need_summary": False, "iteration": 0}

class LocationReviewerAgent:
    def analyze_location_results(self, state: State):
        util_st_log("LocationReviewerAgent started...")
        raw_locations = str(state["location_results"])
        
        # 2. Explicitly tell the model NOT to waste tokens on a thinking process
        prompt = (
            f"""You are a location matcher for a UK house price search.

        User query: {state["location"]}

        Candidate matches found in the data, as column=value (level, score):
        {raw_locations}

        Levels: 1 = exact, 2 = whole word, 3 = partial, 4 = fuzzy (score shown).
        Rules:
        - Use only values that appear in the candidates above, copied exactly.
        - Prefer lower levels over higher levels.
        - Choose at most one value per column.
        - Only include a column if it helps match what the user asked for.
        - If no candidate fits the query, or every term has no matches, answer {{}}.

        Example 1
        Query: Croydon, London
        Candidates:
        "CROYDON": Town/City=CROYDON (level 1); Borough=CROYDON (level 1)
        "LONDON": Town/City=LONDON (level 1); Borough=CITY OF LONDON (level 2); County=GREATER LONDON (level 2)
        Answer: {{"Borough": "CROYDON", "County": "GREATER LONDON"}}

        Example 2
        Query: Zzzz
        Candidates:
        "ZZZZ": no matches
        Answer: {{}}

        Reply with one JSON object, nothing else, no formatting to specify JSON. No explanation."""
        )
        # if state.get("summary_feedback"):
        #     prompt += f"\n\nFeedback from reviewer to incorporate: {state['summary_feedback']}"

        try:
            response = client.chat.completions.create(
                # model="mlx-community/gemma-4-e4b-it-4bit",

                model = "jedisct1/gemma-4-E2B-it-txt-mlx-4bit",
                # STRICTLY use only 'user' role for Gemma
                messages=[{"role": "user", "content": prompt}],
                max_tokens=2000
            )

            message = response.choices[0].message
            
            if hasattr(message, 'content') and message.content:
                insights = message.content.strip()
            elif hasattr(message, 'reasoning') and message.reasoning:
                # Local server put the actual text inside the reasoning block
                insights = message.reasoning.strip()
                # Clean up internal "thinking process" meta-text if the model ignored our prompt
                if "thinking process" in insights.lower():
                    util_st_log("Note: Model returned thinking process as insights. Using it as fallback.")
            else:
                insights = "Error: The model returned a response, but both content and reasoning fields were empty."
        
        except Exception as e:
            insights = f"Analyze agent API Error ({type(e).__name__}): {str(e)}"
            print("\n\n ",insights)
        util_st_log(f"Insights generated ({len(insights)} chars): {insights[:50]}...")
        return {"allowed_modes": state["allowed_modes"], "location_results": state["location_results"],  "matched_location":insights, "iteration": state["iteration"], "summary_feedback": None, "location": state["location"], "area_insight": "", "df_results": []}

class HouseReviewerAgent:
    def house_pc(self, state: State, max_retries: int = 3):
        locations = state["matched_location"]
        util_st_log(f"Finding house detail info")
        location_dict = ast.literal_eval(locations) if isinstance(locations, str) else locations
        filtered_df, _ = filter_house_df(location_dict)
        util_st_log(f"Found {len(filtered_df)} matching houses.")
        main_content.write("No matching houses found." if filtered_df.empty else f"Found {len(filtered_df)} matching houses.")
        postcode_filtered_df = filtered_df.assign(longitude=filtered_df["Postcode"].apply(longitude_latitude_from_postcode).str[0], latitude=filtered_df["Postcode"].apply(longitude_latitude_from_postcode).str[1])
        print(f"Filtered DataFrame postcodes results: {postcode_filtered_df}")
        postcodes = postcode_filtered_df["Postcode"].tolist()
        list_postcodes = []
        for i in range(0, len(postcodes), 100):
            postcode_batch = postcodes[i:i + 100]
            payload = {"postcodes": postcode_batch}
            response = requests.post(
                "https://api.postcodes.io/postcodes",
                json=payload
            ).json()
            list_postcodes.extend(
                item["result"]
                for item in response.get("result", [])
                if item.get("result")
            )
        lsoa_mapping = {
            item["postcode"]: item["lsoa"]
            for item in list_postcodes
        }
        police_force_mapping = {
            item["postcode"]: item["pfa"]
            for item in list_postcodes
        }
        postcode_filtered_df["LSOA"] = (
            postcode_filtered_df["Postcode"].map(lsoa_mapping)
        )
        postcode_filtered_df["PFA"] = (
            postcode_filtered_df["Postcode"].map(police_force_mapping)
        )
        print("FINIDSHED HOUSE PC")
        return {"allowed_modes": state["allowed_modes"], "location_results": state["location_results"],"df_results": postcode_filtered_df, "unfiltered_df_results": postcode_filtered_df,  "matched_location":state["matched_location"], "iteration": state["iteration"], "summary_feedback": None, "location": state["location"], "area_insight": ""}

def filter_by_crime_safe(postcode_filtered_df):
    population_df = pd.read_csv("/Users/danishanrahulan/Downloads/ons_population_19_24/Mid-2024 LSOA 2021-Table 1.csv",skiprows=3)
    lsoa_scores= create_police_force_df(postcode_filtered_df)
    lsoa_scores["LSOA name"] = lsoa_scores["LSOA name"].str.strip().str.lower()
    population_df["LSOA 2021 Name"] = (
        population_df["LSOA 2021 Name"].str.strip().str.lower()
    )
    weighted_score_with_population = crime_calcualtion_per_year(lsoa_scores, population_df, 'LSOA 2021 Name')
    safe = weighted_score_with_population.loc[weighted_score_with_population["safety_score"] > 64]
    filter_by_crime_safe = postcode_filtered_df.loc[postcode_filtered_df["LSOA"].str.lower().isin(safe["LSOA name"])]

    postcode_filtered_df = postcode_filtered_df.loc[postcode_filtered_df["LSOA"].str.lower().isin(safe["LSOA name"])]
    postcode_filtered_df["LSOA"] = (
        postcode_filtered_df["LSOA"].str.strip().str.lower()
    )
    filter_by_crime = postcode_filtered_df.merge(
            safe[["LSOA name","safety_score"]],
            left_on="LSOA",
            right_on="LSOA name",
            how="left"
        )
    filter_by_crime = filter_by_crime.drop(columns=["LSOA"])
    return filter_by_crime_safe, filter_by_crime

LOADERS = {
    "tube": lambda: stops_to_df(get_tfl_data("tube,overground,elizabeth-line,dlr,tram")),
    "national-rail": sort_national_rail,
    # "bus": lambda: stops_to_df(get_tfl_data("bus")),
}

MODE_ALIASES = {"dlr": "tube", "overground": "tube",
                "elizabeth-line": "tube", "tram": "tube"}

def normalise_modes(requested):
    modes = {MODE_ALIASES.get(m, m) for m in requested}
    unsupported = modes - LOADERS.keys()
    if unsupported:
        print(f"Skipping unsupported modes: {sorted(unsupported)}")
    return modes & LOADERS.keys()


def get_station_dfs(modes):
    dfs = {}
    for mode in modes:
        df = LOADERS[mode]()
        if df is not None and not df.empty:
            dfs[mode] = df
        else:
            print(f"No station data for {mode}, skipping")
    return dfs


def calculate_radius(max_time, radius_60):
    return radius_60 * (max_time / 60)

def applicable_stations(transport_df, destination_detail):
    transport_df["lat"] = pd.to_numeric(transport_df["lat"], errors="coerce")
    transport_df["lon"] = pd.to_numeric(transport_df["lon"], errors="coerce")
    print("destination detail ", destination_detail)
    dest_coords = (destination_detail['lat'], destination_detail['lon'])

    # 2. Compute geodesic distance row by row
    transport_df["distance_to_destination"] = [
        geopy.distance.geodesic((lat, lon), dest_coords).km
        if pd.notnull(lat) and pd.notnull(lon)
        else None
        for lat, lon in zip(transport_df["lat"], transport_df["lon"])
    ]
    return transport_df

def filter_homes_df_with_transport(houses_df, valid_transports, mode):
    matching_col = f"matching_{mode}_stations"
    houses_df[matching_col] = houses_df[f"nearest_{mode}_stations"].apply(
        lambda stations: [s for s in stations if s in valid_transports]
    )
    houses_df = houses_df.loc[
        houses_df[matching_col].map(lambda stations: len(stations) > 0)
    ].copy()
    return houses_df

def transport_gathering(stations_df, houses_df, destination, max_distance, mode):
    nearby = applicable_stations(stations_df, destination["selected_destination"])
    nearby = nearby[nearby["distance_to_destination"] <= max_distance]
    if nearby.empty:
        return nearby

    houses_df = closest_transports(stations_df, houses_df, mode)
    valid = set(nearby["name"])
    houses_df = filter_homes_df_with_transport(houses_df, valid, mode)
    used = {s for stations in houses_df[f"matching_{mode}_stations"] for s in stations}
    return nearby[nearby["name"].isin(used)], houses_df


def transport_filtering(state, houses_df, modes):

    station_dfs = get_station_dfs(modes)
    if not station_dfs:
        raise ValueError("None of the requested modes have station data")

    max_time = state["spec"]["commute"]["max_minutes"]
    distances = {
        m: calculate_radius(TRANSPORT_60_MIN[m], max_time)
        for m in station_dfs
        if m in TRANSPORT_60_MIN
    }

    destination = transport_locations_options(
        station_dfs.get("national-rail"),
        station_dfs.get("tube"),
        station_dfs.get("bus"),
        state["spec"]["commute"]["to"],
        set(station_dfs),
    )
    stations_by_mode = {}
    for mode, stations_df in station_dfs.items():
        if mode not in distances:
            continue
        stations_by_mode[mode], houses_df = transport_gathering(stations_df, houses_df, destination, distances[mode], mode)
    return destination, houses_df, stations_by_mode
    

def next_monday_dt():
    now = datetime.now(timezone.utc)
    days_ahead = 7 - now.weekday()  # Monday is 0, Sunday is 6
    next_monday = now + timedelta(days=days_ahead)

    # Set a specific time (e.g., 08:00:00Z) and format for JSON
    return next_monday.replace(hour=9, minute=0, second=0, microsecond=0)

def journey_time(valid_stations, stations, destination, max_time, tfl_flag =False):
    print("WORKING out commute times for each station")
    dt = next_monday_dt()
    for index, station in stations.iterrows():
        key = (station["name"],destination["name"] )
        if tfl_flag:
            if key not in TRANSPORT_CACHE:
                TRANSPORT_CACHE[key] = tfl_travel_time(station["id"], destination["id"], dt, max_time)
        else:
            if key not in TRANSPORT_CACHE:
                print(f"calling transitous for {station}, and the flag is {tfl_flag}")
                station_coord = f"{station["lat"]},{station["lon"]}"
                destination_coord = f"{destination["lat"]},{destination["lon"]}"
                # TRANSPORT_CACHE[key] = transitous_travel_time(station_coord, destination_coord, dt.isoformat(), max_time)

        journey = TRANSPORT_CACHE[key]
        if journey:
            valid_stations[station["name"]] = TRANSPORT_CACHE[key]
    return valid_stations


def transport_locations_options(national_rail_df, tube_df, bus_df, destination, modes):
    destination = destination.lower().replace("station", "")
    mode_dfs = {
        "national-rail": national_rail_df,
        "tube": tube_df,
        # "bus": bus_df,
    }
    similar_stops = {}
    print(f"Destination for contains ",destination)
    print(modes)
    for mode, df in mode_dfs.items():
        if mode in modes:
            similar_stops[mode] =  (
                df.loc[
                    df["name"].str.contains(destination, case=False, na=False, regex=False),
                    ["id", "name", "lat", "lon"],
                ]
                .drop_duplicates(subset="name")
            )
            print(similar_stops[mode])

    print(f"similar stops check\n",similar_stops)
    options = [
            {"id": x["id"], "name": x["name"], "type": mode, "lat": x["lat"], "lon": x["lon"]}
            for mode in modes
            if mode in similar_stops
            for x in similar_stops[mode].to_dict("records")
        ]
    selected = interrupt({
        "type": "destination_selection",
        "options": options
    })
    print({
        "selected_destination": selected
    })
    return {
        "selected_destination": selected
    }

def closest_transports(transport_df, houses_df, transport_type):
    transport_coords = np.radians(
        transport_df[["lat", "lon"]].to_numpy()
    )
    tree = BallTree(transport_coords, metric="haversine")
    house_coords = np.radians(
        houses_df[["latitude", "longitude"]].to_numpy()
    )

    radius_km = 2
    radius_radians = radius_km / 6371

    indices, distances = tree.query_radius(
        house_coords,
        r=radius_radians,
        return_distance=True,
        sort_results=True
    )
    houses_df[f"nearest_{transport_type}_stations"] = [
        transport_df.iloc[idx]["name"].tolist()
        for idx in indices
    ]
    houses_df[f"{transport_type}_station_distances_km"] = [
        [round(dist * 6371, 2) for dist in distances]
        for distances in distances
    ]
    return houses_df

def epc_filtering(epc_details, house_df):
    print("epc_filtering function")
    print(epc_details)
    epc_rating = epc_details.get("epc_ratings")
    max_floor_area = epc_details.get('max_floor_area_sqft')
    min_floor_area = epc_details.get('min_floor_area_sqft')
    min_rooms = epc_details.get('min_rooms')
    max_rooms = epc_details.get('max_rooms')
    mask = pd.Series(True, index=house_df.index)

    if epc_rating:
        mask &= house_df["energy_band"].isin(epc_rating)
    if min_floor_area is not None:
        mask &= house_df["floor_area"] >= min_floor_area
    if max_floor_area is not None:
        mask &= house_df["floor_area"] <= max_floor_area
    if min_rooms is not None:
        mask &= house_df["rooms"] >= min_rooms
    if max_rooms is not None:
        mask &= house_df["rooms"] <= max_rooms

    return house_df.loc[mask]

def green_space_pollution(filtering_home_df_copy):
    filtering_home_df_copy = filtering_home_df_copy.dropna(subset=["longitude", "latitude"])
    houses_clustered, clusters = cluster_houses(
        filtering_home_df_copy,
        eps=100,
        min_samples=3
    )
    query = build_green_space_query(clusters, radius=500)
    output = fetch_overpass(query)
    results_df = green_space_clusters(clusters, output)

    results_df[["pm25", "no2"]] = results_df.apply(
        lambda row: air_pollution(row["latitude"], row["longitude"]),
        axis=1,
        result_type="expand",
    )

    houses_clustered = houses_clustered.merge(
        results_df[["cluster", "green_space_count", "pm25", "no2"]],
        on="cluster",
        how="left"
    )
    return houses_clustered

def free_data(state):
    print(f"free_data_node:")
    requested_filter_by_crime = None
    filter_by_crime = None
    user_chosen_destination = None
    modes_transport = None
    spec_set = set(state["spec"]["amenities"])
    spec_set.update({"commute"} if state["spec"]["commute"]else {})
    spec_set.update({"property"} if state["spec"]["property"]else {})
    spec_set.update({"green"} if state["spec"]["green"]else {})
    spec_set.update({"air"} if state["spec"]["air"]else {})
    wanted = spec_set & STAGE_KEYS["free_data"]   # e.g. {"safe", "good_school_ofsted"}
    matched_location = state["matched_location"]
    modes = normalise_modes(state["allowed_modes"]) if state["allowed_modes"] else None
    filtering_home_df_copy = state["df_results"].copy()
    print(f"WANTED LIST\n{wanted}")
    if "safe" in wanted:
        print("call police data")
        filtering_home_df_copy, filter_by_crime = filter_by_crime_safe(filtering_home_df_copy)
    if "property" in wanted:
        print("EPC")
        print(state["spec"]["property"])
        filtering_home_df_copy = epc_filtering(state["spec"]["property"],filtering_home_df_copy )
    if "commute" in wanted:
        print("commute")
        print(state["spec"]["commute"])
        print(state["allowed_modes"])
        user_chosen_destination, filtering_home_df_copy, modes_transport = transport_filtering(state, filtering_home_df_copy, modes)
        print("MAX TIME IS ", state["spec"]["commute"])
        valid_stations = {}
        print(modes)
        for mode in modes:
            tfl_flag = True if mode == "tube" else False
            valid_stations = journey_time(valid_stations, modes_transport[mode], user_chosen_destination['selected_destination'],state["spec"]["commute"]["max_minutes"], tfl_flag)
        for mode, stations_df in modes_transport.items():
            filtering_home_df_copy = filter_homes_df_with_transport(filtering_home_df_copy, valid_stations, mode)

    filtering_home_df_copy = green_space_pollution(filtering_home_df_copy)
    if "green" in wanted:
        print("filtering for green")
        filtering_home_df_copy = filtering_home_df_copy.dropna(subset=["green_space_count"])
    if "air" in wanted:
        print("filtering for clean")
        filtering_home_df_copy = filtering_home_df_copy.loc[
            (filtering_home_df_copy["pm25"].isin(["Excellent", "Good"]))
            | (filtering_home_df_copy["no2"].isin(["Excellent", "Good"]))
            ] 
    print("FOUND HOMES")
    print(filtering_home_df_copy)
    print(len(filtering_home_df_copy))
    return {"selected_destination":user_chosen_destination, "applicable_transports":modes_transport, "allowed_modes": state["allowed_modes"], "location_results": state["location_results"],"df_results": filtering_home_df_copy, "unfiltered_df_results":filter_by_crime,  "matched_location":state["matched_location"], "iteration": state["iteration"], "summary_feedback": None, "location": state["location"], "area_insight": ""}

def general_places(state):
    print(f"general_places:")
    return state
def specific_places(state):
    print(f"specific_places:")
    return state
def report(state):
    print(f"report:")
    return state
def no_matches(state):
    print(f"no_matches: ")
    return state

# NEXT is """Crime information""" and """EPC data""" and """House analysis""" and """House area insight"""
class HouseareaInsightAgent:
    def house_area_insight(self, state: State, max_retries: int = 3):
        locations = state["matched_location"]
        # util_st_log(f"Finding house details...")
        location_dict = ast.literal_eval(locations) if isinstance(locations, str) else locations
        borough = location_dict.get("Borough")
        if borough:
            util_st_log(f"Finding house details for borough: {borough}...")
            area_insight = price_distribution(borough)
            util_st_log(f"Area insight: {area_insight}")
        else:
            util_st_log("No borough found in matched location. Cannot provide area insight.")
            area_insight = "No borough found in matched location."
        return {"location_results": state["location_results"],  "matched_location":state["matched_location"], "df_results": state["df_results"], "iteration": state["iteration"], "summary_feedback": None, "location": state["location"], "area_insight": area_insight}

# Present engery information as have it now 
class EnergyEfficiencyInsightAgent:
    def energy_efficiency_insight(self, state: State, max_retries: int = 3):

        df_houses = state["df_results"]
        if df_houses.empty:
            util_st_log("No house data available for energy efficiency analysis.")
            return {"location_results": state["location_results"],  "matched_location":state["matched_location"], "df_results": state["df_results"], "iteration": state["iteration"], "summary_feedback": None, "location": state["location"], "area_insight": state["area_insight"], "efc_data": []}
        df_houses = df_houses.sample(n=10).reset_index(drop=True)  # Shuffle the DataFrame and get sample of 10 rows
        efc_data = []
        habitable_room_counts = 0
        total_floor_area = 0
        heating_costs = 0
        potential_energy_efficiency_bands = []
        for index, row in df_houses.iterrows():
            params = f"postcode={row['Postcode'].replace(' ', '+').upper()}&address={row['Door_number'].upper()}+{row['Street'].replace(' ', '+').upper()}"
            util_st_log(f"Fetching energy efficiency data for {params}...")
            data = get_property_room_count(url=EFC_BASE_URL, params=params)
            if not data:
                util_st_log(f"No energy efficiency data found for {params}.")
                continue
            habitable_room_counts += int(data['data'].get("habitable_room_count", 0))
            total_floor_area += float(data['data'].get('total_floor_area', 0))
            heating_dict = data['data'].get('heating_cost_current')
            heating_costs += float(heating_dict.get('value', 0)) if heating_dict else 0
            potential_energy_efficiency_bands.append(data['data'].get('potential_energy_efficiency_band'))
            # Here you would call your function to fetch the energy efficiency data
            # For demonstration, we'll just append a mock dictionary
            efc_data.append({"Address": params, "EPC Rating": "B", "EPC Score": 85})
        print(f"Total habitable room counts: {habitable_room_counts}, Total floor area: {total_floor_area}, Total heating costs: {heating_costs}, Potential energy efficiency bands: {potential_energy_efficiency_bands}")
        print(f"Average habitable room counts: {habitable_room_counts / 10}, Average floor area: {total_floor_area / 10}, Average heating costs: {heating_costs / 10}, Most common potential energy efficiency band: {max(set(potential_energy_efficiency_bands), key=potential_energy_efficiency_bands.count)}")
        return {"location_results": state["location_results"],  "matched_location":state["matched_location"], "df_results": state["df_results"], "iteration": state["iteration"], "summary_feedback": None, "location": state["location"], "area_insight": state["area_insight"], "efc_data": efc_data}

# Present crime infomation as have it? 
class CrimeInformationAgent:
    def crime_information(self, state: State, max_retries: int = 3):
        locations = state["matched_location"]
        util_st_log(f"Finding crime information...")
        location_dict = ast.literal_eval(locations) if isinstance(locations, str) else locations
        borough = location_dict.get("Borough")
        town_city = location_dict.get("Town/City")
        if borough and town_city:
            location_name = f"{borough}, {town_city}"
            util_st_log(f"Finding crime information for {location_name}...")
            main_content.write(f"debug: {location_dict}...")
            # temp year
            year = 2024
            s, w, n, e = get_borough_bounding_poly(location_name)
            poly = f"{n},{w}:{n},{e}:{s},{e}:{s},{w}"
            all_crimes_year = [
                crime
                for month in range(1, 13)
                for crime in get_crimes_in_polygon(poly, f"{year}-{month:02d}")
            ]
            lsoas_locations = get_postcode_losas(all_crimes_year)
            crime_per_year_1000 = crime_calcualtion(len(all_crimes_year), population_data(year), 'LSOA 2021 Name', lsoas_locations)

            year = int(datetime.now().year) -3
            month = int(datetime.now().month)
            crime_difference_per_year, crime_each_year = crimes_trend(location_name, year, month)

            print(f"Total Crimes for {year}: {len(all_crimes_year)}")
            print(f"Crime Rate (per 1,000): {crime_per_year_1000:.2f}")
            print(f"Crime difference per year: {crime_difference_per_year}")
            print(f"Crime each year: {crime_each_year}")
            util_st_log(f"Total Crimes for {year}: {len(all_crimes_year)}")
            util_st_log(f"Crime Rate (per 1,000): {crime_per_year_1000:.2f}")
            util_st_log(f"Crime difference per year: {crime_difference_per_year}")
            util_st_log(f"Crime each year: {crime_each_year}")
            crime_information = {
                f"total_crimes_for_{year}": len(all_crimes_year),
                "crime_rate_per_1000": crime_per_year_1000,
                "crime_difference_per_year": crime_difference_per_year,
                "crime_each_year": crime_each_year
            }
        else:
            util_st_log("No borough found in matched location. Cannot provide crime information.")
            crime_information = []
        return {"location_results": state["location_results"],  "matched_location":state["matched_location"], "df_results": state["df_results"], "iteration": state["iteration"], "summary_feedback": None, "location": state["location"], "area_insight": state["area_insight"], "efc_data": state.get("efc_data", []), "crime_information": crime_information}

# class AnalysisAgent:
#     def analyze_data(self, state: State):
#         util_st_log("AnalysisAgent started...")
#         raw_emails = str(state["email_results"])
#         truncated_emails = raw_emails[:4000] 
        
#         # 2. Explicitly tell the model NOT to waste tokens on a thinking process
#         prompt = (
#             "You are an expert data analyst.\n"
#             "Summarize the following email and/or calendar data in clear, informative built points, highlighting in chronological order and most important/urgent emails and/or events. For each section have an emoji alongside heading.\n"
#             "CRITICAL: Do not write a thinking process, intro notes, or internal monologue. "
#             "Output ONLY the final summary paragraphs directly.\n\n"
#             f"Data\n"
#             f" - Calendar events:{str(state['calendar_results'])}"
#             f" - Emails:{truncated_emails}\n"
#         )
#         if state.get("summary_feedback"):
#             prompt += f"\n\nFeedback from reviewer to incorporate: {state['summary_feedback']}"

#         try:
#             response = client.chat.completions.create(
#                 # model="mlx-community/gemma-4-e4b-it-4bit",

#                 model = "jedisct1/gemma-4-E2B-it-txt-mlx-4bit",
#                 # STRICTLY use only 'user' role for Gemma
#                 messages=[{"role": "user", "content": prompt}],
#                 max_tokens=2000
#             )

#             message = response.choices[0].message
            
#             if hasattr(message, 'content') and message.content:
#                 insights = message.content.strip()
#             elif hasattr(message, 'reasoning') and message.reasoning:
#                 # Local server put the actual text inside the reasoning block
#                 insights = message.reasoning.strip()
#                 # Clean up internal "thinking process" meta-text if the model ignored our prompt
#                 if "thinking process" in insights.lower():
#                     util_st_log("Note: Model returned thinking process as insights. Using it as fallback.")
#             else:
#                 insights = "Error: The model returned a response, but both content and reasoning fields were empty."
        
#         except Exception as e:
#             insights = f"Analyze agent API Error ({type(e).__name__}): {str(e)}"
#             print("\n\n ",insights)
#         util_st_log(f"Insights generated ({len(insights)} chars): {insights[:50]}...")
#         return {"email_results": state["email_results"],  "calendar_results":state["calendar_results"], "insights": insights, "iteration": state["iteration"], "summary_feedback": None, "email": state["email"], "event": state["event"]}

# class ReviewerAgent:
#     def review_insights(self, state: State, max_iterations=2):
#         review_prompt = f"You are an expert reviewer.\n\nReview the following email and/or calendar event report for clarity and quality. If revision is needed, start your response with exactly 'Needs revision'.\n\nReport:\n{state['insights']}"
        
#         try:
#             response = client.chat.completions.create(
#                 # model="mlx-community/gemma-4-e4b-it-4bit",
#                 model = "jedisct1/gemma-4-E2B-it-txt-mlx-4bit",
#                 # STRICTLY use only 'user' role for Gemma
#                 messages=[{"role": "user", "content": review_prompt}],
#                 max_tokens=2000
#             )

#             # Safety fallback to prevent NoneType errors
#             raw_content = response.choices[0].message.content
#             summary_feedback = raw_content.strip() if raw_content else ""
        
#         except Exception as e:
#             summary_feedback = f"Review agent API Error: {str(e)}"

#         # This will no longer crash because summary_feedback is guaranteed to be a string
#         need_revision = "Needs revision" in summary_feedback and state["iteration"] < max_iterations

#         util_st_log(f"Review feedback: {summary_feedback[:50]}... | Needs revision: {need_revision}")
        
#         return {"email_results": state["email_results"],  "calendar_results":state["calendar_results"], "insights": state["insights"], "iteration": state["iteration"] + 1, "summary_feedback": summary_feedback if need_revision else None, "email": state["email"], "event": state["event"], "need_summary": need_revision}

# class ReportCompilerAgent:
#     def compile_report(self, state: State):
#         main_content.write(state["insights"])
#         return state


def next_stage(current):
    def router(state):
        print(f"Routing from stage: {current}")
        print(f"check spec {state["spec"]}")
        spec_set = set(state["spec"]["amenities"])
        spec_set.update({"commute"} if state["spec"].get("commute") else {})
        spec_set.update({"property"} if state["spec"].get("property")else {})
        spec_set.update({"green"} if state["spec"].get("green")else {})
        spec_set.update({"air"} if state["spec"].get("air")else {})
        print(f"spec state is {spec_set }")
        # print(f"check {spec_set & STAGE_KEYS[stage]}")
        if not state["matched_location"]:
            print("No matched_location found, routing to no_matches")
            return "no_matches"
        for stage in ORDER[ORDER.index(current) + 1:]:
            print(f"checking stage{spec_set} and {spec_set}")
            if stage == "report" or spec_set & STAGE_KEYS[stage]:
                return stage
    return router

# Instantiate agents
location_gatherer = AreaGathererAgent()
location_reviewer = LocationReviewerAgent()
house_review_pc = HouseReviewerAgent()
house_area_insight = HouseareaInsightAgent()
energy_efficiency_insight = EnergyEfficiencyInsightAgent()
crime_information_agent = CrimeInformationAgent()
# analysis_agent = AnalysisAgent()
# reviewer_agent = ReviewerAgent()
# report_compiler = ReportCompilerAgent()

# Build the state graph
builder = StateGraph(State)

builder.add_node("location_gatherer", location_gatherer.location_check)
# builder.add_node("location_reviewer", location_reviewer.analyze_location_results)
# builder.add_node("house_review_pc", house_review_pc.house_pc)
# builder.add_node("free_data", free_data)
# builder.add_node("specific_places", specific_places)
# builder.add_node("general_places", general_places)
builder.add_node("report", report)
# builder.add_node("no_matches", no_matches)
# builder.add_node("house_area_insight", house_area_insight.house_area_insight)
# builder.add_node("energy_efficiency_insight", energy_efficiency_insight.energy_efficiency_insight)
# builder.add_node("crime_information_agent", crime_information_agent.crime_information)
# builder.add_node("analyze_data", analysis_agent.analyze_data)
# builder.add_node("review_insights", reviewer_agent.review_insights)
# builder.add_node("compile_report", report_compiler.compile_report)

builder.add_edge(START, "location_gatherer")
# builder.add_edge("location_gatherer", "location_reviewer")
# builder.add_edge("location_reviewer", "house_review_pc")
# builder.add_edge("house_review_pc", "house_area_insight")
# for stage in ORDER[:-1]:
#     builder.add_conditional_edges(stage, next_stage(stage), ORDER[1:] + ["no_matches"])
# builder.add_edge("house_area_insight", "energy_efficiency_insight")
# builder.add_edge("energy_efficiency_insight", "crime_information_agent")
# builder.add_edge("house_area_insight", "analyze_data")

# FIXED: Changed from conditional_edges to standard add_edge since it's a guaranteed path
# builder.add_edge("analyze_data", "review_insights") 

# builder.add_conditional_edges("review_insights", lambda state: "analyze_data" if state["need_summary"] else "compile_report")



builder.add_edge("report", END)
graph = builder.compile(checkpointer=get_checkpointer())
with main_content.form("search_form"):
    user_search = st.text_input("Where are you looking?","Merton, London, with good schools and indian restaurants, all in walking distance")
    # change london transport to dlr, tram, tube and bus, ect
    allow_london_transport = st.checkbox("Allow London transport", value=True)
    allow_national_rail = st.checkbox("Allow National Rail", value=True)
    # my_number = st.slider('Number of rooms', 1, 10)
    submitted = st.form_submit_button("Generate Report")

if submitted:
    allowed_modes = []
    if allow_london_transport:
        allowed_modes.extend(["tube", "dlr", "overground", "elizabeth-line"])
    if allow_national_rail:
        allowed_modes.append("national-rail")
    initial_state = {
                    "user_search": user_search,
                    "allowed_modes": allowed_modes or None,
                    "need_summary": False,
                    "iteration": 0,
                    "location": ""}
    st.session_state.thread_id = str(uuid.uuid4())      # fresh run
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    with st.spinner(f"Agents are researching {user_search}... Check logs for details."):
        # Using streamlit spinner for better UX while running
        result = graph.invoke(initial_state, config)
        st.session_state.pending = result.get("__interrupt__")
# pending state when needing to clarify destination for commute 
if st.session_state.pending:
    payload = st.session_state.pending[0].value
    names = [o.get("name") for o in payload["options"] if o.get("name")]
    if len(names) >0: 
        choice = st.selectbox("Which destination did you mean?", names)
        print(f"possible destations found {names}")
        chosen = next(o for o in payload["options"] if o["name"] == choice)
        if st.button("Confirm destination"):
            result = graph.invoke(Command(resume=chosen), config)
            st.session_state.pending = result.get("__interrupt__")  # None when finished
            st.rerun()
    else:
        main_content.write(f"Re-running search as no matching destination for commute found")     
        result = graph.invoke(Command(resume=None), config)
        st.session_state.pending = result.get("__interrupt__")
        st.rerun()


# clean up code running of what works (easier to read)
# connect google maps BUT DONT RUN, so have flow of each function working and such 
# edge cases for all 