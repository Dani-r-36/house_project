"""
parser_prompt.py

Prompt + parser for turning a house-hunting request into a small JSON spec.
The allowed-key list is built from the live tables in amenity_lookup.py.

Spec shape:
  {"area": str | None,
   "amenities": [key, ...],
   "commute": {"to": str, "max_minutes": int} | None,
   "property": {"epc_ratings": [..], "min_floor_area_sqft", "max_floor_area_sqft",
                "min_rooms", "max_rooms"} | None,
   "green": bool,
   "air": "clean" | "ok" | None,
   "max_distance_miles": float}
"""
import json

from map_text import AMENITIES, BRANDS, DATA_SOURCES, resolve

# Keys that are expressed through a spec field instead of the "amenities" list.
# They are hidden from the prompt's key list. If the model emits one anyway,
# parse_query converts it (see FIELD_ALIASES).
FIELD_KEYS = {"commute", "clean_air", "park"}
FIELD_ALIASES = {"park": ("green", True), "clean_air": ("air", "clean")}

DEFAULT_DISTANCE = 2.0
DEFAULT_COMMUTE_MINUTES = 60
EPC_RATINGS = set("ABCDEFG")
AIR_VALUES = {"clean": "clean", "good": "clean", "ok": "ok", "okay": "ok"}

# Placeholders are swapped with .replace() so the JSON braces never need escaping.
PARSER_PROMPT = """You convert a house-hunting request into JSON.
Reply with one JSON object only. No explanation, no markdown, no code fences.

Fields:
- "area": the place the user wants to live, e.g. "Merton, London". Use null if none is given.
- "amenities": a list of strings, one per thing the user wants nearby or true of the area.
  Each string must be copied exactly from the allowed keys below.
  If nothing fits, use the user's own short word instead.
  Only include what the user asked for.
- "commute": {"to": "<place>", "max_minutes": <number>} if the user wants to commute somewhere, otherwise null.
  If they give no time, use 60. Round the minutes down to a multiple of 15. Never put commuting in "amenities".
- "property": {"epc_ratings": <list>, "min_floor_area_sqft": <number>, "max_floor_area_sqft": <number>, "min_rooms": <number>, "max_rooms": <number>}
  if the user specifies EPC, floor-area or room-count requirements, otherwise null.
  "epc_ratings" is a list of acceptable ratings, using only A, B, C, D, E, F or G. Use [] if none requested.
  Any floor-area or room value that is not specified is null.
- "green": true if the user wants parks or green spaces nearby, otherwise false. Never null.
- "air": "clean" if they want clean air or low pollution, "ok" if they want okay, medium or tolerable air quality, otherwise null.
- "max_distance_miles": a number, how far the amenities may be from the house.
  If the user states a distance, use it.
  "walking distance" -> 0.5
  "nearby", "close" or "local" -> 1.0
  Nothing said -> 2.0
  This does not apply to the commute.

Rules:
- A safe area, low crime or "not dodgy" -> "safe". Violent or knife crime specifically -> "violence_low".
- A quiet or peaceful area -> "quiet". Energy efficient or cheap to heat -> "energy_efficient".
- Parks and green spaces go in "green", never in "amenities". Air quality goes in "air", never in "amenities".
- Schools, including "good" or "top" schools -> "school".
- A cuisine replaces the generic word: "vietnamese restaurants" -> "vietnamese", not "restaurant".
- Named chains use their brand key: "Morley's" -> "morleys", "Pepe's Piri Piri" -> "pepes".
- "Bank station" or "the City" is a commute destination, never the amenity "bank".
- EPC: A is the best rating and G is the worst.
- An exact EPC rating -> only that rating. "EPC C or above" -> ["A", "B", "C"]. "EPC B to D" -> ["B", "C", "D"].
- Floor area is always returned in square feet. If no unit is given, assume square feet.
  1 square metre = 10.7639 square feet. Round to the nearest whole number.
- "at least", "minimum" or "over" a floor area -> "min_floor_area_sqft". "at most", "maximum" or "under" -> "max_floor_area_sqft".
- A single floor-area value with no qualifier -> "min_floor_area_sqft".
- Rooms are whole numbers. "at least", "minimum" or "over" -> "min_rooms". "at most", "maximum" or "under" -> "max_rooms".
- A single room value with no qualifier -> "min_rooms".
- If no EPC, floor-area or room requirement is given, return "property": null.
- Always include every field, even when its value is null or false.
- Use lower-case JSON values: true, false, null.

Allowed keys, by group:
<<KEYS>>

Example 1
Request: I want to find a house in Croydon, London with schools, restaurants and parks nearby.
Answer: {"area": "Croydon, London", "amenities": ["school", "restaurant"], "commute": null, "property": null, "green": true, "air": null, "max_distance_miles": 1.0}

Example 2
Request: Looking in Merton, London for vietnamese restaurants, Pepe's Piri Piri and Morley's within 0.5 miles, good schools, and most importantly a safe area.
Answer: {"area": "Merton, London", "amenities": ["vietnamese", "pepes", "morleys", "school", "safe"], "commute": null, "property": null, "green": false, "air": null, "max_distance_miles": 0.5}

Example 3
Request: Somewhere with a tube station and a gym on a quiet street.
Answer: {"area": null, "amenities": ["tube", "gym", "quiet"], "commute": null, "property": null, "green": false, "air": null, "max_distance_miles": 2.0}

Example 4
Request: Clapham, London, cafes within walking distance and under 45 minutes to Canary Wharf, low pollution.
Answer: {"area": "Clapham, London", "amenities": ["cafe"], "commute": {"to": "Canary Wharf", "max_minutes": 45}, "property": null, "green": false, "air": "clean", "max_distance_miles": 0.5}

Example 5
Request: Zzzz
Answer: {"area": null, "amenities": [], "commute": null, "property": null, "green": false, "air": null, "max_distance_miles": 2.0}

Example 6
Request: Merton, London, EPC C or above and at least 800 sq ft and 2 rooms.
Answer: {"area": "Merton, London", "amenities": [], "commute": null, "property": {"epc_ratings": ["A", "B", "C"], "min_floor_area_sqft": 800, "max_floor_area_sqft": null, "min_rooms": 2, "max_rooms": null}, "green": false, "air": null, "max_distance_miles": 2.0}

Example 7
Request: Somewhere with a tube station and a gym on a quiet street, with green spaces and okay air quality.
Answer: {"area": null, "amenities": ["tube", "gym", "quiet"], "commute": null, "property": null, "green": true, "air": "ok", "max_distance_miles": 2.0}

Request: <<QUERY>>
Answer:"""


def key_list() -> str:
    """Grouped allowed keys, built from the live lookup tables."""
    groups: dict[str, list[str]] = {}
    for k, v in {**AMENITIES, **BRANDS}.items():
        if k not in FIELD_KEYS:
            groups.setdefault(v["group"], []).append(k)
    groups["data (non-search)"] = [k for k in DATA_SOURCES if k not in FIELD_KEYS]
    return "\n".join(f"{g}: {', '.join(ks)}" for g, ks in groups.items())


def build_parser_prompt(query: str) -> str:
    return PARSER_PROMPT.replace("<<KEYS>>", key_list()).replace("<<QUERY>>", query.strip())


def _number(value, as_int=False):
    """Non-negative number or None. Booleans and junk give None."""
    if value is None or isinstance(value, bool):
        return None
    try:
        n = float(value)
    except (TypeError, ValueError):
        return None
    if n < 0:
        return None
    return int(round(n)) if as_int else n


def _clean_property(p) -> dict | None:
    if not isinstance(p, dict):
        return None
    ratings = p.get("epc_ratings") or []
    if isinstance(ratings, str):
        ratings = list(ratings)
    ratings = sorted({str(r).strip().upper() for r in ratings} & EPC_RATINGS)

    prop = {
        "epc_ratings": ratings,
        "min_floor_area_sqft": _number(p.get("min_floor_area_sqft"), as_int=True),
        "max_floor_area_sqft": _number(p.get("max_floor_area_sqft"), as_int=True),
        "min_rooms": _number(p.get("min_rooms"), as_int=True),
        "max_rooms": _number(p.get("max_rooms"), as_int=True),
    }
    for lo, hi in (("min_floor_area_sqft", "max_floor_area_sqft"), ("min_rooms", "max_rooms")):
        if prop[lo] is not None and prop[hi] is not None and prop[lo] > prop[hi]:
            prop[lo], prop[hi] = prop[hi], prop[lo]
    if not ratings and all(v is None for k, v in prop.items() if k != "epc_ratings"):
        return None
    return prop


def parse_query(raw: str) -> dict:
    """Turn the model's reply into a clean spec. Never raises; falls back to defaults."""
    default = {"area": None, "amenities": [], "commute": None, "property": None,
               "green": False, "air": None, "max_distance_miles": DEFAULT_DISTANCE}
    try:
        data = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
    except ValueError:
        return default
    if not isinstance(data, dict):
        return default

    g = data.get("green")
    green = g is True or (isinstance(g, str) and g.strip().lower() == "true")
    air = AIR_VALUES.get(str(data.get("air") or "").strip().lower())

    amenities = []
    for term in data.get("amenities") or []:
        key = resolve(str(term))          # maps synonyms, drops unknown words
        if key in FIELD_ALIASES:          # model put a field-style key in the list
            field, value = FIELD_ALIASES[key]
            if field == "green":
                green = True
            elif air is None:
                air = value
        elif key and key not in FIELD_KEYS and key not in amenities:
            amenities.append(key)

    commute = None
    c = data.get("commute")
    if isinstance(c, dict) and c.get("to"):
        minutes = _number(c.get("max_minutes"), as_int=True) or DEFAULT_COMMUTE_MINUTES
        minutes = min(max(minutes // 15 * 15, 15), 180)      # 15-minute steps
        commute = {"to": str(c["to"]).strip(), "max_minutes": minutes}

    dist = _number(data.get("max_distance_miles"))
    dist = DEFAULT_DISTANCE if dist is None else dist

    return {
        "area": data.get("area") or None,
        "amenities": amenities,
        "commute": commute,
        "property": _clean_property(data.get("property")),
        "green": green,
        "air": air,
        "max_distance_miles": min(max(dist, 0.1), 10.0),
    }