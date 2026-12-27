import os
import time
import requests
import pandas as pd
import re
from rapidfuzz import fuzz, process, utils
import itertools
import string
import numpy as np
from geopy.geocoders import Nominatim
import ast
from dotenv import load_dotenv
from datetime import date

load_dotenv()

POSTCODE = r"^([A-Z]{1,2}\d[A-Z\d]? ?\d[A-Z]{2}|GIR ?0A{2})$"
OUTWARD_CODE = r"^[A-Z]{1,2}\d[A-Z\d]?$"

EFC_API_KEY = os.getenv('ENERGY_PERFORMANCE_KEY')
EFC_BASE_URL = "https://api.get-energy-performance-data.communities.gov.uk/api/domestic/search?"

TRANSPORT_60_MIN = {
    "bus":15,
    "tube": 25,
    "national-rail": 50
}

""""house location validation and search functions"""
def filter_house_df(location_dict):
    Borough, Town_City, County, Postcode = location_dict.get("Borough"), location_dict.get("Town/City"), location_dict.get("County"), location_dict.get("Postcode")
    print(f"Filtering DataFrame for Borough: {Borough}, Town/City: {Town_City}, County: {County}, Postcode: {Postcode}")
    houses_df = pd.read_csv("/Users/danishanrahulan/Downloads/house_prices_formated_with_epc.csv")
    original_df = houses_df.copy()
    houses_df = houses_df.dropna(subset=["Borough", "Town/City", "County", "Postcode"])
    houses_df = houses_df[houses_df["Price"] > 0]
    houses_df = houses_df.drop_duplicates(subset=["Borough", "Town/City", "County", "Postcode"])
    mask = pd.Series(True, index=houses_df.index)
    mask &= houses_df["Borough"].str.upper() == Borough.upper() if Borough is not None else mask
    mask &= houses_df["Town/City"].str.upper() == Town_City.upper() if Town_City is not None else mask  
    mask &= houses_df["County"].str.upper() == County.upper() if County is not None else mask
    mask &= (
            houses_df["Postcode"].str.replace(" ", "", regex=False).str.upper()
            == Postcode.replace(" ", "").upper()
        ) if Postcode is not None else mask
    return (houses_df[mask], original_df) if Borough or Town_City or County or Postcode else (None, None)

# def get_houses_postcode(filtered_df):
#     if filtered_df is not None and not filtered_df.empty:
#         set(filtered_df["Postcode"].str.replace(" ", "", regex=False).str.upper().unique().tolist())
#     return []

def load_houses_data(file_path):
    houses_df = pd.read_csv(file_path)
    return houses_df

def df_prerequists(houses_df):
    trans_table = str.maketrans('', '', string.punctuation)
    house_df_borough_list = houses_df["Borough"].unique()
    house_df_borough_list = [
        item.translate(trans_table) if isinstance(item, str) else item 
        for item in house_df_borough_list
    ]
    house_df_town_list = houses_df["Town/City"].unique()
    house_df_town_list = [
        item.translate(trans_table) if isinstance(item, str) else item 
        for item in house_df_town_list
    ]
    house_df_county_list = houses_df["County"].unique()
    house_df_county_list = [
        item.translate(trans_table) if isinstance(item, str) else item 
        for item in house_df_county_list
    ]
    house_df_outward_code_list = houses_df["outward_code"].unique()
    house_df_postcode_list = houses_df["Postcode"].str.replace(' ', '').str.strip().unique()
    return house_df_borough_list, house_df_town_list, house_df_county_list, house_df_outward_code_list, house_df_postcode_list

def serach(place_query, house_df_borough_list, house_df_town_list, house_df_county_list, house_df_outward_code_list, house_df_postcode_list):
    matched_place = []
    print(f"place_query is {set(place_query)}")
    for place in set(place_query):
        place = re.sub(r'[^\w\s&]', '', place).strip().upper()
        if not place: continue
        if re.match(OUTWARD_CODE, place):
            print(f"{place} hit regex")
            outward_hit = place if place in house_df_outward_code_list else None
            if outward_hit:
                matched_place.append({place: [("outward_code", place, 1, None)]})
            else:
                matched_place.append({place: []})
            continue
        elif re.match(POSTCODE, place):
            place = place.replace(' ', '').strip()
            postcode_hit = place if place in house_df_postcode_list else None
            if postcode_hit:
                matched_place.append({place: [("Postcode", place, 1, None)]})
            else:
                matched_place.append({place: []})
            continue
        matched_place += matches(place, house_df_borough_list, house_df_town_list, house_df_county_list) 
    return matched_place

def matches(place, house_df_borough_list, house_df_town_list, house_df_county_list):
    matched_places = []
    places = []
    location_lists = {
    "Town/City": house_df_town_list,
    "Borough": house_df_borough_list,
    "County": house_df_county_list,
    }
    for col, l in location_lists.items():
        total_matches = 0
        single_column_match = col if place in l else None
        if single_column_match:
            places.extend([(single_column_match, place, 1, None)])
        else:
            pattern = fr'\b{re.escape(place)}\b'
            column_match = [(col,item) for item in l if isinstance(item, str) and re.search(pattern,item)]
            if len(column_match)>0:
                total_matches = len(column_match)
                if len(column_match) > 5:
                    column_match = column_match[:5]
                places.extend([(loc, plac, 2, None) for loc, plac in column_match])
            else:
                if len(place) > 2:
                    column_match = [(col,item) for item in l if isinstance(item, str) and place in item]
                    if len(column_match)>0:
                        total_matches = len(column_match)
                        if len(column_match) > 5:
                            column_match = column_match[:5]
                        places.extend([(loc, plac, 3, None) for loc, plac in column_match])
    if len(places) < 2 and len(place) > 2:
        places=fuzzy_search(place, location_lists, places)
    if places:
        found_details = {place: places} if total_matches == 0 else {place: places, "total_matches": total_matches, "truncated": True}
        matched_places.append(found_details)
    else:
        matched_places.append({place: []})
    return matched_places

def fuzzy_search(place, location_lists, places):
    for col, l in location_lists.items():
        fuzz_list = process.extract(place, location_lists[col], scorer=fuzz.WRatio, score_cutoff=85, limit=3, processor=utils.default_process)
        if len(fuzz_list) > 0:
            fuzz_list = fuzzy_top(fuzz_list)
            places.extend([(col, plac[0], 4, plac[1]) for plac in fuzz_list])
    return places

def fuzzy_top(fuzz_list):
    top_item = None
    for a, b in itertools.combinations(fuzz_list, 2):
        difference = abs(a[1] - b[1])
        if difference > 5:
            top_item = a if a[1] > b[1] else b
    return [top_item] if top_item else fuzz_list

def get_locations(query):
    if query:
        place_query = [x.strip() for x in query.split(",") if x.strip()]
        houses_df = load_houses_data("/Users/danishanrahulan/Downloads/house_prices_formated.csv")
        house_df_borough_list, house_df_town_list, house_df_county_list, house_df_outward_code_list, house_df_postcode_list = df_prerequists(houses_df)
        check = serach(place_query, house_df_borough_list, house_df_town_list, house_df_county_list, house_df_outward_code_list, house_df_postcode_list)
        return check
    return []

# query = "Southwark, London"
# print(get_locations(query))
# place_query = [x.strip() for x in query.split(",") if x.strip()]
# houses_df = load_houses_data("/Users/danishanrahulan/Downloads/house_prices_formated.csv")
# house_df_borough_list, house_df_town_list, house_df_county_list, house_df_outward_code_list, house_df_postcode_list = df_prerequists(houses_df)
# check = serach(place_query, house_df_borough_list, house_df_town_list, house_df_county_list, house_df_outward_code_list, house_df_postcode_list)
# print(check)

"""Price distribution in areas"""
def price_distribution(location):
    df = pd.read_csv("/Users/danishanrahulan/Downloads/house_prices_formated.csv")
    searched_df =df.loc[df["Borough"]== location]
    area_summary = searched_df.groupby('outward_code')['Price'].agg(
        total_sales='count',
        median_price='median',
        mean_price='mean',
        min_price='min',
        max_price='max'
    ).reset_index()
    area_summary = area_summary.sort_values(by='median_price', ascending=False)
    return area_summary


"""long lat search"""
# geolocator = Nominatim(user_agent="houses")
# location = geolocator.geocode("Merton, London")
# print(location)
# print(location.address)
# print((location.latitude, location.longitude))

"""EFC (energy performance) API search"""
def efc_api_call(search_url, params):
    time.sleep(0.2)
    headers = {
        "Authorization": f"Bearer {EFC_API_KEY}",
        # "Authorization": f"Basic {encoded_token}",
        "Accept": "application/json"
    }
    
    try:
        response = requests.get(search_url, headers=headers, params=params)
        print(response.request.url)
        response.raise_for_status() 
        data = response.json()
        return data
    except requests.exceptions.HTTPError as err:
            print(f"HTTP Error: {err}")
            if response.status_code == 401:
                print("Hint: Check that your email and API key are correct and activated.")
    except Exception as e:
        print(f"An error occurred: {e}")

def get_property_room_count(url: str, params: str):
    """
    Queries the UK EPC database and returns the number of habitable rooms.
    """
    data = efc_api_call(url, params)
    # Check if the API returned any matching rows
    data = data.get("data") if data else None

    if not data:
        print("No property found matching that address.")
        return None
    property_data_code = data[0].get("certificateNumber")
    return efc_api_call("https://api.get-energy-performance-data.communities.gov.uk/api/certificate?", f"certificate_number={property_data_code}") if property_data_code else None
    

    # Replace with a real residential postcode and street
# data = get_property_room_count(url=EFC_BASE_URL, params="postcode=CR7+8PX&address=182+MOFFAT+ROAD")
# import data to use
# print(data['data']["habitable_room_count"])
# print(data['data']['total_floor_area'])
# print(data['data']['heating_cost_current'])
# print(data['data']['potential_energy_efficiency_band'])


"""Police data for crime rates 2024 and before"""

def get_borough_bounding_poly(location_name, coords = False):
    params = {
        "q": location_name,
        "format": "json",
    }
    url = f"https://nominatim.openstreetmap.org/search"
    headers = {"User-Agent": "CrimeDataApp/1.0"}
    res = requests.get(url, headers=headers, params=params).json()

    if not res:
        return None
    s, n, w, e = [float(x) for x in res[0]["boundingbox"]]
    if not coords:
        return (s, w, n, e)
    return (s, w, n, e), (float(res[0]["lon"]), float(res[0]["lat"]))

def get_crimes_in_polygon(poly, date="2025-01"):
    url = f"https://data.police.uk/api/crimes-street/all-crime?poly={poly}&date={date}"
    time.sleep(0.2)
    res = requests.get(url)
    return res.json()

def get_postcode_losas(crimes):
    geolocations = [
        {
            "longitude": float(crime['location']['longitude']),
            "latitude": float(crime['location']['latitude']),
            "limit": 1
        }
        for crime in crimes 
        if crime.get('location') and crime['location'].get('longitude') and crime['location'].get('latitude')
    ]
    chunk_size = 100
    chunks = [geolocations[i:i + chunk_size] for i in range(0, len(geolocations), chunk_size)]
    all_lsoas = []
    for chunk in chunks:
        payload = {"geolocations": chunk}
        res = requests.post("https://api.postcodes.io/postcodes", json=payload).json()
        
        for result in res.get('result', []):
            if result['result']:
                all_lsoas.append(result['result'][0]['lsoa'])
    return all_lsoas

def crime_calcualtion(total_crimes_year, pop_df,lsoa_column, all_lsoas):
    print("inside crime calcuation")
    if isinstance(all_lsoas,list):
        unique_locations = {str(x).lower() for x in all_lsoas}
    else:
        unique_locations = str(all_lsoas).lower()
    filtered_po = pop_df.loc[pop_df[lsoa_column].str.lower().isin(unique_locations)]
    print("Requested LSOAs:", unique_locations)
    print("Matched rows:")
    print(filtered_po[[lsoa_column, "Total"]])
    total_populations_2024 = pd.to_numeric(filtered_po["Total"].str.replace(",", "", regex=False)).sum()
    print("Population:", total_populations_2024)
    print("Crimes:", total_crimes_year)
    return (total_crimes_year/total_populations_2024) *1000

def population_data(year):
    if year == 2024:
        return pd.read_csv("/Users/danishanrahulan/Downloads/ons_population_19_24/Mid-2024 LSOA 2021-Table 1.csv",skiprows=3,)
    elif year == 2023:
        return pd.read_csv("/Users/danishanrahulan/Downloads/ons_population_19_24/Mid-2023 LSOA 2021-Table 1.csv",skiprows=3,)
    elif year == 2022:
        return pd.read_csv("/Users/danishanrahulan/Downloads/ons_population_19_24/Mid-2022 LSOA 2021-Table 1.csv",skiprows=3,)
    elif year == 2021:
        return pd.read_csv("/Users/danishanrahulan/Downloads/ons_population_19_24/Mid-2021 LSOA 2021-Table 1.csv",skiprows=3,)
    elif year == 2020:
        return pd.read_csv("/Users/danishanrahulan/Downloads/ons_population_19_24/Mid-2020 LSOA 2021-Table 1.csv",skiprows=3,)
    elif year == 2019:
        return pd.read_csv("/Users/danishanrahulan/Downloads/ons_population_19_24/Mid-2019 LSOA 2021-Table 1.csv",skiprows=3,)
    else:
        raise ValueError("Year not supported. Please choose from 2019, 2020, 2021, 2022, 2023, or 2024.")

# year = 2024
# location_name = "Elephant & castle, London"
# s, w, n, e = get_borough_bounding_poly(location_name)
# poly = f"{n},{w}:{n},{e}:{s},{e}:{s},{w}"
# all_crimes_year = [
#     crime
#     for month in range(1, 13)
#     for crime in get_crimes_in_polygon(poly, f"{year}-{month:02d}")
# ]
# lsoas_locations = get_postcode_losas(all_crimes_year)
# crime_per_year_1000 = crime_calcualtion(len(all_crimes_year), population_data(year), 'LSOA 2021 Name', lsoas_locations)
# print(f"Total Crimes: {len(all_crimes_year)}")
# print(f"Crime Rate (per 1,000): {crime_per_year_1000:.2f}")

""""Crime trend analysis"""

def crimes_trend(location, back_year, last_month):
    crimes_100_year = []
    for year in range (back_year, 2025):
        s,w,n,e = get_borough_bounding_poly(location)
        poly = f"{n},{w}:{n},{e}:{s},{e}:{s},{w}"
        all_crimes_year = [
            crime
            for month in range(last_month, 13)
            for crime in get_crimes_in_polygon(poly, f"{year}-{month:02d}")
        ] + [
            crime
            for month in range(1, last_month)
            for crime in get_crimes_in_polygon(poly, f"{year + 1}-{month:02d}")
        ]
        lsoas_locations = get_postcode_losas(all_crimes_year)
        pop_df = population_data(year)
        crimes_that_year = crime_calcualtion(len(all_crimes_year), pop_df, 'LSOA 2021 Name', lsoas_locations)
        crimes_100_year.append(crimes_that_year) 
    return ([j-i for i, j in zip(crimes_100_year[:-1], crimes_100_year[1:])] , crimes_100_year)

# year = int(datetime.now().year) -3
# month = int(datetime.now().month)
# crime_difference_per_year, crime_each_year = crimes_trend("Elephant & castle, London", year, month)


LATEST_POLICE_CSV = "/Users/danishanrahulan/Downloads/police_force_2026_09"
def create_police_force_df(postcode_filtered_df):
    police_files = []
    li = []
    weights = {
        "Homicide": 10,
        "Sexual offences": 8,
        "Robbery": 7,
        "Violence with injury": 7,
        "Possession of weapons": 6,
        "Burglary": 5,
        "Violence without injury": 4,
        "Theft from the person": 4,
        "Vehicle crime": 3,
        "Criminal damage arson": 3,
        "Public order": 2.5,
        "Shoplifting": 2,
        "Other theft": 2,
        "Bicycle theft": 1.5,
        "Drugs": 1.5,
        "Anti-social behaviour": 1,
        "Other crime": 2,
    }
    police_force_list = set(postcode_filtered_df["PFA"].dropna())
    directory = os.listdir(LATEST_POLICE_CSV)
    for police_force in police_force_list:
        for fname in directory:
            file_path = LATEST_POLICE_CSV + os.sep + fname
            if os.path.isfile(file_path):
                f = open(LATEST_POLICE_CSV + os.sep + fname, 'r')
                if police_force in f.read(): police_files.append(file_path)
    if len(police_files)>0:
        for file in police_files:
            df = pd.read_csv(file, index_col=None, header=0)
            li.append(df)
    if len(li)>0:
        police_force_pd = pd.concat(li, axis=0, ignore_index=True)
        print(postcode_filtered_df.columns)
        filtered_postcode_police_data = police_force_pd[police_force_pd["LSOA name"].isin(postcode_filtered_df["LSOA"])]
        filtered_postcode_police_data["severity_score"] = filtered_postcode_police_data["Crime type"].map(weights)
        lsoa_scores = (
            filtered_postcode_police_data
            .groupby("LSOA name", as_index=False)["severity_score"]
            .sum()
        )
        return lsoa_scores
    return None

def crime_calcualtion_per_year(total_crimes_year_lsoa, pop_df,lsoa_column):
    print("inside crime calcuation")
    total_crimes_year_lsoa = total_crimes_year_lsoa.merge(
        pop_df[[lsoa_column, "Total"]],
        left_on="LSOA name",
        right_on=lsoa_column,
        how="left"
    )
    total_crimes_year_lsoa = total_crimes_year_lsoa.drop(columns=[lsoa_column])
    total_crimes_year_lsoa["severity_score"] = total_crimes_year_lsoa["severity_score"].astype(float)
    total_crimes_year_lsoa["Total"] = total_crimes_year_lsoa["Total"].str.strip().str.replace(",", "").astype(int)

    total_crimes_year_lsoa["crime_per_pop"] = (
        total_crimes_year_lsoa["severity_score"]
        / total_crimes_year_lsoa["Total"]
    ) * 1000

    total_crimes_year_lsoa["safety_score"] = (
        100
        * np.exp(
            -total_crimes_year_lsoa["crime_per_pop"]
            * np.log(2)
            / 20
        )
    )
    print(f"total crimes which is na ",
        total_crimes_year_lsoa["Total"].isna().sum()
    )
    return total_crimes_year_lsoa


# population_df = pd.read_csv("/Users/danishanrahulan/Downloads/ons_population_19_24/Mid-2024 LSOA 2021-Table 1.csv",skiprows=3)
# lsoa_scores= police_force_df(postcode_filtered_df)
# lsoa_scores["LSOA name"] = lsoa_scores["LSOA name"].str.strip().str.lower()
# population_df["LSOA 2021 Name"] = (
#     population_df["LSOA 2021 Name"].str.strip().str.lower()
# )
# weighted_score_with_population = crime_calcualtion_per_year(lsoa_scores, population_df, 'LSOA 2021 Name')
# safe = weighted_score_with_population.loc[weighted_score_with_population["safety_score"] > 64]
# postcode_filtered_df.loc[postcode_filtered_df["LOSA"].str.lower().isin(safe["LSOA name"])]

"""postcode extraction list"""

def longitude_latitude_from_postcode(postcode):
    url = f"https://api.postcodes.io/postcodes/{postcode}"
    response = requests.get(url)
    if response.status_code == 200:
        data = response.json()
        if data['status'] == 200:
            return data['result']['longitude'], data['result']['latitude']
    return None, None

def get_houses_postcode(filtered_df):
    if filtered_df is not None and not filtered_df.empty:
        return set(filtered_df["Postcode"].str.upper().unique().tolist())


"""Transport links"""
NATIONAL_RAIL_API = f"https://api1.raildata.org.uk/1010-nationalrail-knowledgebase-stations-feed-_json_---production5_0/stations"
TFL_DATA_API = f"https://api.tfl.gov.uk/StopPoint/Mode/"
NATIONAL_RAIL_API_KEY = os.getenv('NATIONAL_RAIL_KEY')
TFL_API_KEY = os.getenv('TFL_API_KEY')
def get_all_national_data():
    headers={"x-apikey":NATIONAL_RAIL_API_KEY, "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36", "Accept": "application/json",}
    response = requests.get(NATIONAL_RAIL_API, headers = headers)

    if response.status_code == 200:
        print("got national rail station data")
        return response.json()
    else:
        print(response.status_code)
        print(response.text)
        print(f"Error {response.status_code}: {response.text}")
        return None

TFL_DES_API = "https://api.tfl.gov.uk/Journey/JourneyResults/"

def tfl_travel_time(station, destination, next_monday, max_time):
    durations = []
    url = f"{TFL_DES_API}{station}/to/{destination}"

    params = {
        "date": next_monday.strftime("%Y%m%d"),
        "time": next_monday.strftime("%H%M"),
        "timeIs": "Arriving",
        "app_key": TFL_API_KEY,
    }

    response = requests.get(url, params=params)
    response.raise_for_status()

    data = response.json()
    journeys_found = data.get("journeys")
    if not journeys_found:
        return None
    durations =[journey.get("duration") for journey in journeys_found if journey.get("duration")is not None and journey.get("duration") <= max_time]
    return min(durations) if len(durations) else None


def transitous_travel_time(station_coor, destination_coor, next_monday, max_time):
    url = f"{TRANSITOUS_BASE}/api/v6/plan"

    params = {
        "fromPlace": station_coor,
        "toPlace": destination_coor,
        "time": next_monday,
        "arriveBy": "true",
        "numItineraries": 3,
        "maxTransfers":3,
        "maxTravelTime":max_time,
    }
    print("doing transitous call")
    print(station_coor)
    print(destination_coor)
    print(url)
    print(params)
    response = requests.get(
        url,
        params=params,
        headers=TRANSITOUS_HEADERS
    )
    response.raise_for_status()
    data = response.json()
    journeys_found = data["itineraries"]
    if not journeys_found:
        return None
    durations = [journey["duration"] / 60 for journey in journeys_found if journey.get("duration") is not None ]
    print("transitous times are ", durations)
    return min(durations) if len(durations) else None


def get_tfl_data(modes):
    all_stops = []
    page = 1
    while True:
        url = f"{TFL_DATA_API}{modes}"
        params = {
            "app_key": TFL_API_KEY,
            "page": page,
        }
        response = requests.get(url, params=params)
        response.raise_for_status()
        data = response.json()
        stops = data["stopPoints"]
        all_stops.extend(stops)
        print(
            f"Page {data['page']}: "
            f"{len(stops)} stops "
            f"/ {data['total']} total"
        )
        # We've received everything
        if len(all_stops) >= data["total"]:
            break
        page += 1
    return all_stops

def sort_national_rail():
    data = get_all_national_data()
    return pd.DataFrame([
        {
            "name": station["name"],
            "id": station["crsCode"],
            "postcode": station["address"]["postcode"],
            "lat": station["location"]["latitude"],
            "lon": station["location"]["longitude"],
            "operator": (
                station["stationOperator"]["name"]
                if station["stationOperator"]
                else None
            ),
        }
        for station in data["stations"]
    ])

def stops_to_df(stops):
    return pd.DataFrame([
        {
            "id": stop.get("id"),
            "name": stop.get("commonName"),
            "lat": stop.get("lat"),
            "lon": stop.get("lon"),
            "place_type": stop.get("placeType"),
        }
        for stop in stops
    ])

def get_all_station_df(modes):
    national_rail_df, tube_df, bus_df = None, None, None
    if "tube" in modes:
        rail_stops = get_tfl_data("tube,overground,elizabeth-line,dlr,tram")
        tube_df = stops_to_df(rail_stops)
    # bus_stops = get_tfl_data("bus")
    # bus_df = stops_to_df(bus_stops)
    if "national-rail" in modes:
        national_rail_df = sort_national_rail()
    return national_rail_df, tube_df, bus_df


TRANSITOUS_BASE = "https://api.transitous.org"
TRANSITOUS_HEADERS = {"User-Agent": "house_planner/1.0"}

def find_station(name):
    r = requests.get(f"{TRANSITOUS_BASE}/api/v1/geocode",
                        params={"text": name}, headers=TRANSITOUS_HEADERS)
    r.raise_for_status()
    results = r.json()
    stops = [x for x in results if x.get("type") == "STOP"]
    best = (stops or results)[0]
    return best["id"]  # or f'{best["lat"]},{best["lon"]}'

def journeys(origin, dest, arrive):
    r = requests.get(f"{TRANSITOUS_BASE}/api/v5/plan", headers=TRANSITOUS_HEADERS, params={
        "fromPlace": find_station(origin),
        "toPlace": find_station(dest),
        "time": arrive,
        "arriveBy":True,
        "maxTransfers": 2,
    })
    r.raise_for_status()

    return [it for it in r.json()["itineraries"]]


# green space and pollution 
from sklearn.cluster import DBSCAN

def cluster_houses(df, eps=100, min_samples=3):

    df = df.copy()

    # Ensure coordinates are numeric
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")

    # Remove missing coordinates
    df = df.dropna(subset=["latitude", "longitude"])

    # Remove invalid geographic coordinates
    df = df[
        df["latitude"].between(-90, 90) &
        df["longitude"].between(-180, 180)
    ].copy()

    if df.empty:
        print("No valid house coordinates available.")
        return df, pd.DataFrame()

    coords = np.radians(df[["latitude", "longitude"]].values)

    earth_radius = 6371000

    dbscan = DBSCAN(
        eps=eps / earth_radius,
        min_samples=min_samples,
        metric="haversine"
    )

    df["cluster"] = dbscan.fit_predict(coords)

    clusters = (
        df[df["cluster"] != -1]
        .groupby("cluster")
        .agg(
            latitude=("latitude", "mean"),
            longitude=("longitude", "mean"),
            house_count=("cluster", "size")
        )
        .reset_index()
    )

    return df, clusters

def build_green_space_query(clusters, radius=500):

    queries = []

    for _, cluster in clusters.iterrows():
        lat = cluster["latitude"]
        lon = cluster["longitude"]

        for element in ["way", "relation"]:
            queries.append(
                f'{element}["leisure"~"^(park|garden|nature_reserve)$"]'
                f'(around:{radius},{lat},{lon});'
            )

            queries.append(
                f'{element}["landuse"~"^(grass|meadow|forest|recreation_ground)$"]'
                f'(around:{radius},{lat},{lon});'
            )

    query = f"""
    [out:json][timeout:60];
    (
        {"".join(queries)}
    );
    out center tags;
    """

    return query


EMAIL = os.getenv('EMAIL')

def fetch_overpass(query, max_retries=5):

    url = "https://overpass-api.de/api/interpreter"

    headers = {
        "User-Agent": f"CrimeDataApp/1.0 (contact: {EMAIL})",
        "Accept": "application/json",
    }

    for attempt in range(max_retries):
        try:
            response = requests.post(
                url,
                data={"data": query},
                headers=headers,
                timeout=120
            )

            if response.status_code == 200:
                return response.json()

            if response.status_code not in [429, 502, 503, 504]:
                response.raise_for_status()

            wait = 2 ** (attempt + 1)
            print(f"Overpass busy ({response.status_code}). Retrying in {wait}s...")
            time.sleep(wait)

        except requests.RequestException as e:
            if attempt == max_retries - 1:
                raise

            wait = 2 ** (attempt + 1)
            print(f"Request failed: {e}. Retrying in {wait}s...")
            time.sleep(wait)

    raise RuntimeError("Overpass API unavailable after maximum retries")

def green_space_clusters(clusters, output):
    results = []
    elements = output.get("elements", [])

    for _, cluster in clusters.iterrows():
        lat = cluster["latitude"]
        lon = cluster["longitude"]

        nearby_spaces = []
        for element in elements:
            # Check whether the element belongs to this cluster's radius
            if element["type"] == "node":
                space_lat = element.get("lat")
                space_lon = element.get("lon")
            else:
                center = element.get("center", {})
                space_lat = center.get("lat")
                space_lon = center.get("lon")

            if space_lat is None or space_lon is None:
                continue

            # Haversine distance
            from math import radians, sin, cos, sqrt, atan2

            R = 6371000

            dlat = radians(space_lat - lat)
            dlon = radians(space_lon - lon)

            a = (
                sin(dlat / 2) ** 2
                + cos(radians(lat))
                * cos(radians(space_lat))
                * sin(dlon / 2) ** 2
            )

            distance = 2 * R * atan2(sqrt(a), sqrt(1 - a))

            if distance <= 500:
                nearby_spaces.append({
                    "name": element.get("tags", {}).get("name", "Unnamed"),
                    "distance_m": round(distance),
                    "type": element["type"],
                    "id": element["id"]
                })

        results.append({
            "cluster": cluster["cluster"],
            "latitude": lat,
            "longitude": lon,
            "house_count": cluster["house_count"],
            "green_space_count": len(nearby_spaces),
            "green_spaces": nearby_spaces
        })

    results_df = pd.DataFrame(results)
    return results_df

from openaq import OpenAQ
import json
from pathlib import Path
from openaq.core.exceptions import HTTPRateLimitError

# _CACHE_PATH = Path(__file__).resolve().parent / "openaq_sensor_cache.json"
_CACHE_PATH = Path("openaq_sensor_cache.json").resolve().parent / "openaq_sensor_cache.json"
_CACHE_TTL_SECONDS = 86_400  # 24 hours
OPEN_AQ_KEY = os.getenv('OPEN_AQ_KEY')
_openaq_client = None

def _get_openaq_client() -> OpenAQ:
    global _openaq_client
    if _openaq_client is None:
        _openaq_client = OpenAQ(api_key=OPEN_AQ_KEY, auto_wait=True)
    return _openaq_client

def _load_sensor_cache() -> dict[int, list[float]]:
    if not _CACHE_PATH.exists():
        return {}
    raw = json.loads(_CACHE_PATH.read_text())
    now = time.time()
    return {
        int(k): entry
        for k, entry in raw.items()
        if now - entry["ts"] < _CACHE_TTL_SECONDS
    }


def _save_sensor_cache(cache: dict[int, dict]) -> None:
    _CACHE_PATH.write_text(json.dumps({str(k): v for k, v in cache.items()}))


_SENSOR_CACHE: dict[int, dict] = _load_sensor_cache()

def _get_sensor_values(client: OpenAQ, sensor_id: int, pollutant: str, max_retries: int = 4) -> list[float]:
    entry = _SENSOR_CACHE.get(sensor_id)
    if entry and (time.time() - entry["ts"] < _CACHE_TTL_SECONDS):
        return entry["values"]

    for attempt in range(max_retries):
        try:
            measurements = client.measurements.list(
                sensors_id=sensor_id,
                data="days",
                date_from=date(2026, 1, 1),
                date_to=date(2026, 12, 31),
                limit=1000,
            )
            values = [
                float(m.value)
                for m in measurements.results
                if m.value is not None and float(m.value) >= 0
            ]
            _SENSOR_CACHE[sensor_id] = {"ts": time.time(), "values": values}
            _save_sensor_cache(_SENSOR_CACHE)
            return values
        except HTTPRateLimitError:
            wait = 2 ** (attempt + 1)
            print(f"429 on sensor {sensor_id} ({pollutant}), retrying in {wait}s...")
            time.sleep(wait)
        except Exception as e:
            print(
                f"Skipping sensor {sensor_id} ({pollutant}): "
                f"{type(e).__name__}, status={getattr(e, 'status_code', 'unknown')}: {e}"
            )
            _SENSOR_CACHE[sensor_id] = {"ts": time.time(), "values": []}
            _save_sensor_cache(_SENSOR_CACHE)
            return []

    return []

def air_pollution(lat, lon):
    client = _get_openaq_client()
    pm25_rating = None
    no2_rating = None
    pm25 = {0:"Excellent", 5:"Good", 10:"Moderate", 15:"Poor", 20: "Poor", 25:"Very poor"}
    no2 = {0:"Excellent", 10:"Good", 20:"Moderate", 30:"Poor", 40:"Very poor"}
    locations_response = None
    for attempt in range(4):
        try:
            locations_response = client.locations.list(coordinates=(lat, lon), radius=7000, limit=1000)
            break
        except HTTPRateLimitError:
            time.sleep(2 ** (attempt + 1))

    if locations_response is None:
        return None, None

    target_pollutants = ["pm25", "no2"]
    neighborhood_measurements = {"pm25": [], "no2": []}

    for loc in locations_response.results:
        if loc.datetime_last and loc.datetime_last.utc < "2026-01-01":
            continue

        for sensor in loc.sensors:
            pollutant = sensor.parameter.name.lower()
            if pollutant not in target_pollutants:
                continue
            neighborhood_measurements[pollutant].extend(
                _get_sensor_values(client, sensor.id, pollutant)
            )

    for pollutant, values in neighborhood_measurements.items():
        if values:
            yearly_avg = sum(values) / len(values)
            print(f"{pollutant.upper()} average: {yearly_avg:.2f} µg/m³ ({len(values)} measurements)")
            if pollutant == "pm25":
                pm25_rating = pm25.get(5 * round(yearly_avg / 5))
            if pollutant == "no2":
                no2_rating = no2.get(10 * round(yearly_avg / 10))

    print(f"raing it {pm25_rating} {no2_rating}")
    return pm25_rating, no2_rating