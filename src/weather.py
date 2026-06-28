"""Weather feature module for WTA match prediction.

Maps WTA tournament venues to (latitude, longitude) coordinates and fetches
historical daily weather from the Open-Meteo Archive API (free, no key needed).

Caches all results to data/weather_cache.json to minimise API calls.
"""

import json
import time
import urllib.request
import urllib.error
import urllib.parse
from pathlib import Path

import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Venue coordinates
# ---------------------------------------------------------------------------

# Mapping from tourney_name (as it appears in the Sackmann CSVs) to
# (latitude, longitude).  Only tournaments where we are confident of the
# venue are included; missing entries are handled gracefully with NaN.

VENUE_COORDS: dict[str, tuple[float, float]] = {
    # Grand Slams
    "Australian Open":    (-37.8210,  144.9788),  # Melbourne Park
    "Roland Garros":      ( 48.8472,    2.2472),  # Paris, Stade Roland-Garros
    "Wimbledon":          ( 51.4334,   -0.2147),  # London, All England Club
    "US Open":            ( 40.7501,  -73.8496),  # New York, USTA Billie Jean King
    # WTA 1000 / Premier Mandatory
    "Indian Wells":       ( 33.7172, -116.3081),  # Indian Wells Tennis Garden
    "Indian Wells Masters": (33.7172, -116.3081),
    "Miami Open":         ( 25.6882,  -80.2380),  # Hard Rock Stadium
    "Madrid":             ( 40.4538,   -3.6884),  # Caja Mágica
    "Madrid Open":        ( 40.4538,   -3.6884),
    "Rome":               ( 41.9220,   12.4539),  # Foro Italico
    "Italian Open":       ( 41.9220,   12.4539),
    "Internazionali BNL d'Italia": (41.9220, 12.4539),
    "Wuhan":              ( 30.5928,  114.3055),  # Optics Valley International Tennis Center
    "Beijing":            ( 39.9984,  116.4644),  # National Tennis Center
    "China Open":         ( 39.9984,  116.4644),
    "Canadian Open":      ( 43.7200,  -79.4300),  # Sobeys Stadium, Toronto (alternates)
    "Montreal":           ( 45.5017,  -73.5673),  # IGA Stadium
    "Toronto":            ( 43.7200,  -79.4300),
    "Cincinnati":         ( 39.3509,  -84.2833),  # Western & Southern Open
    "Western & Southern Open": (39.3509, -84.2833),
    # WTA 500
    "Dubai":              ( 25.2048,   55.2708),  # Dubai Tennis Stadium
    "Doha":               ( 25.2854,   51.5310),  # Khalifa International Tennis Complex
    "Qatar Total Open":   ( 25.2854,   51.5310),
    "Stuttgart":          ( 48.7758,    9.1829),  # Porsche Arena
    "Charleston":         ( 32.7765,  -79.9311),  # Family Circle Cup / Credit One
    "Birmingham":         ( 52.4862,   -1.8904),  # Edgbaston Priory Club
    "Eastbourne":         ( 50.7692,    0.2810),  # Devonshire Park
    "Bad Homburg":        ( 50.2268,    8.6180),  # Am Roten Hang
    "San Jose":           ( 37.3382, -121.8863),  # SAP Center
    "Stanford":           ( 37.4419, -122.1430),  # Taube Family Tennis Stadium (Mubadala)
    "Mubadala Silicon Valley Classic": (37.4419, -122.1430),
    "Washington":         ( 38.9072,  -77.0369),  # Rock Creek Park Tennis Center
    "Tokyo":              ( 35.6762,  139.6503),  # Ariake Colosseum
    "Pan Pacific Open":   ( 35.6762,  139.6503),
    "Osaka":              ( 34.6937,  135.5023),  # Utsubo Tennis Center
    "Linz":               ( 48.3069,   14.2858),  # TipsArena Linz
    "Guadalajara":        ( 20.6597,  -103.3496), # Akron Estadio de Tenis
    "Akron WTA Finals Guadalajara": (20.6597, -103.3496),
    "Shenzhen":           ( 22.5431,  114.0579),  # Longhua Tennis Center
    "Zhuhai":             ( 22.2710,  113.5767),  # Hengqin International Tennis Center
    # WTA 250 and other common events
    "Auckland":           (-36.8485,  174.7633),  # ASB Tennis Centre
    "Adelaide":           (-34.9285,  138.6007),  # Memorial Drive Tennis Centre
    "Adelaide 1":         (-34.9285,  138.6007),
    "Adelaide 2":         (-34.9285,  138.6007),
    "Brisbane":           (-27.4698,  153.0251),  # Queensland Tennis Centre
    "Hobart":             (-42.8821,  147.3272),  # Domain Tennis Centre
    "Lyon":               ( 45.7640,    4.8357),  # Open Parc
    "Strasbourg":         ( 48.5734,    7.7521),  # Tennis Club de Strasbourg
    "Nottingham":         ( 52.9548,   -1.1581),  # Nottingham Tennis Centre
    "Hertogenbosch":      ( 51.6978,    5.3037),  # Libéma Open
    "'s-Hertogenbosch":   ( 51.6978,    5.3037),
    "Mallorca":           ( 39.5696,    2.6502),  # Santa Ponsa Club de Tenis
    "Lausanne":           ( 46.5197,    6.6323),  # Olympic Museum courts
    "Palermo":            ( 38.1157,   13.3615),  # Circolo del Tennis Palermo
    "Budapest":           ( 47.4979,   19.0402),  # Római Tennis Academy
    "Bucharest":          ( 44.4268,   26.1025),  # Arenele BNR
    "Prague":             ( 50.0755,   14.4378),  # Sparta Prague
    "Bastad":             ( 56.4269,   12.8516),  # Bjorn Borg Arena
    "Båstad":             ( 56.4269,   12.8516),
    "Hamburg":            ( 53.5753,    9.9900),  # Am Rothenbaum
    "San Diego":          ( 32.7157, -117.1611),  # Barnes Tennis Center
    "Chicago":            ( 41.8781,  -87.6298),  # Wintrust Arena
    "Cleveland":          ( 41.4993,  -81.6944),  # Jacobs Pavilion / Agora
    "Ostrava":            ( 49.8209,   18.2625),  # Ostravar Aréna
    "Portoroz":           ( 45.5120,   13.5919),  # Terme & Wellness LifeClass
    "Bogota":             (  4.7110,  -74.0721),  # Compensar Cafam de la Florida
    "Bogotá":             (  4.7110,  -74.0721),
    "Monterrey":          ( 25.6866,  -100.3161), # Club Sonoma
    "Acapulco":           ( 16.8531,  -99.8237),  # GNP Seguros Stadium area
    "Guadalajara WTA":    ( 20.6597,  -103.3496),
    "Nanchang":           ( 28.6820,  115.8579),  # Jiangxi International Tennis Center
    "Tianjin":            ( 39.1336,  117.2054),  # Tianjin Tennis Center
    "Zhengzhou":          ( 34.7472,  113.6249),  # Greenland Central Sports Park
    "Wuhan Open":         ( 30.5928,  114.3055),
    "United Cup":         (-33.8688,  151.2093),  # Sydney (primary venue)
    "Billie Jean King Cup": (0.0, 0.0),           # varies too much — skip
    "Tallinn":            ( 59.4370,   24.7536),  # Tondiraba Ice Hall courts
    "Seoul":              ( 37.5665,  126.9780),  # Olympic Tennis Center
    "Ningbo":             ( 29.8683,  121.5440),  # Ningbo Tennis Center
    "Monastir":           ( 35.7643,   10.8113),  # Monastir Tennis Club
    "Guadalajara Open AKRON": (20.6597, -103.3496),
    "Cluj-Napoca":        ( 46.7712,   23.6236),  # BT Arena / Iuliu Hatieganu
    "Parma":              ( 44.8015,   10.3279),  # Tennis Club Parma
    "Hua Hin":            ( 12.5684,   99.9577),  # True Arena Hua Hin
    "Singapore":          (  1.2897,  103.8501),  # Singapore Indoor Stadium / National TC
    "WTA Finals":         (  1.2897,  103.8501),  # Singapore 2014-2018 (approximate; varies)
    "WTA Finals Singapore": (1.2897,  103.8501),
    "Shenzhen WTA Finals": (22.5431,  114.0579),  # 2019
    "Fort Worth":         ( 32.7555,  -97.3308),  # Dickies Arena
    "WTA Finals Fort Worth": (32.7555, -97.3308),
    "Riyadh":             ( 24.7136,   46.6753),  # Kingdom Arena
    "WTA Finals Riyadh":  ( 24.7136,   46.6753),
    "San Antonio":        ( 29.4241,  -98.4936),  # Freeman Coliseum
    "Shenyang":           ( 41.7968,  123.4291),  # Shenyang Tennis Center
    "Tenerife":           ( 28.1235,  -15.4363),  # Tenerife Lady Open
    "Hiroshima":          ( 34.3853,  132.4553),  # Hiroshima Green Arena
    "Internationaux de Strasbourg": (48.5734, 7.7521),
    "Abierto Mexicano": ( 16.8531,  -99.8237),   # Acapulco
    "Abierto GNP Seguros": (16.8531, -99.8237),  # Acapulco
    "Porsche Tennis Grand Prix": (48.7758, 9.1829), # Stuttgart
    "Nature Valley Classic": (52.4862, -1.8904),  # Birmingham
    "Nature Valley Eastbourne": (50.7692, 0.2810),
    "Nature Valley Nottingham": (52.9548, -1.1581),
    "Rothesay Classic Birmingham": (52.4862, -1.8904),
    "Rothesay Eastbourne": (50.7692, 0.2810),
    "Rothesay International Eastbourne": (50.7692, 0.2810),
    "Rothesay Nottingham": (52.9548, -1.1581),
    "Rothesay Open Nottingham": (52.9548, -1.1581),
    "Open de Provence": (43.5297, 5.4474),  # Aix-en-Provence
    "Open 6ème Sens Lyon": (45.7640, 4.8357),
    "Credit One Bank Charleston": (32.7765, -79.9311),
    "Credit One Charleston": (32.7765, -79.9311),
    "Volvo Car Scandinavian Open": (55.6761, 12.5683),  # Copenhagen
    "Denmark Open": (55.6761, 12.5683),
    "Copenhagen": (55.6761, 12.5683),
    "Chicago Fall Tennis Classic": (41.8781, -87.6298),
    "Transylvania Open": (46.7712, 23.6236),  # Cluj-Napoca
    "Korea Open": (37.5665, 126.9780),  # Seoul
    "Hong Kong": (22.3193, 114.1694),  # Victoria Park tennis courts
    "Hong Kong Open": (22.3193, 114.1694),
    "Zhengzhou Open": (34.7472, 113.6249),
    "Agel Open": (49.8209, 18.2625),  # Ostrava
    "WTA Elite Trophy": (22.5431, 114.0579),  # Zhuhai
    "Phillip Island Trophy": (-38.4942, 145.3561),  # Victoria, Australia (2021)
    "Yarra Valley Classic": (-37.8210, 144.9788),  # Melbourne
    "Gippsland Trophy": (-37.8210, 144.9788),  # Melbourne
    "Grampians Trophy": (-37.6690, 142.8730),  # Ballarat
    "Melbourne Summer Set": (-37.8210, 144.9788),
    "Melbourne 1": (-37.8210, 144.9788),
    "Melbourne 2": (-37.8210, 144.9788),
    "Mubadala Abu Dhabi Open": (24.4539, 54.3773),  # Abu Dhabi
    "Abu Dhabi": (24.4539, 54.3773),
    "ASB Classic": (-36.8485, 174.7633),  # Auckland
    "Hobart International": (-42.8821, 147.3272),
    "Open de Australia - Melbourne 1": (-37.8210, 144.9788),
    # -------------------------------------------------------------------
    # Additional WTA venues (historical + modern, 100+ matches coverage)
    # -------------------------------------------------------------------
    # Major recurring WTA tournaments (1985-2024)
    "Miami":              ( 25.7617,  -80.1918),
    "Key Biscayne":       ( 25.6934,  -80.1626),
    "Berlin":             ( 52.5200,   13.4050),
    "Amelia Island":      ( 30.6380,  -81.4426),
    "Sydney":             (-33.8688,  151.2093),
    "Sydney International": (-33.8688, 151.2093),
    "Hilton Head":        ( 32.2163,  -80.7526),
    "Paris":              ( 48.8566,    2.3522),
    "Paris Indoors":      ( 48.8566,    2.3522),
    "Us Open":            ( 40.7501,  -73.8496),
    "Los Angeles":        ( 34.0522, -118.2437),
    "Luxembourg":         ( 49.6117,    6.1300),
    "Pattaya":            ( 12.9236,  100.8825),
    "Pattaya City":       ( 12.9236,  100.8825),
    "Moscow":             ( 55.7558,   37.6173),
    "Kremlin Cup":        ( 55.7558,   37.6173),
    "Quebec City":        ( 46.8139,  -71.2080),
    "Zurich":             ( 47.3769,    8.5417),
    "Tashkent":           ( 41.2995,   69.2401),
    "Filderstadt":        ( 48.6566,    9.2209),
    "New Haven":          ( 41.3082,  -72.9282),
    "Guangzhou":          ( 23.1291,  113.2644),
    "Barcelona":          ( 41.3874,    2.1686),
    "Estoril":            ( 38.7071,   -9.3977),
    "Scottsdale":         ( 33.4942, -111.9261),
    "Oklahoma City":      ( 35.4676,  -97.5164),
    "Oklahoma":           ( 35.4676,  -97.5164),
    "Memphis":            ( 35.1495,  -90.0490),
    "Gold Coast":         (-28.0167,  153.4000),
    "Eastbourne International": (50.7692, 0.2810),
    "Tampa":              ( 27.9506,  -82.4572),
    "Carlsbad":           ( 33.1581, -117.3506),
    "Manhattan Beach":    ( 33.8847, -118.4109),
    "San Juan":           ( 18.4655,  -66.1057),
    "Delray Beach":       ( 26.4615,  -80.0728),
    "Mahwah":             ( 41.0887,  -74.1438),
    "Sarasota":           ( 27.3364,  -82.5307),
    "Schenectady":        ( 42.8142,  -73.9396),
    "Oakland":            ( 37.8044, -122.2712),
    "Nashville":          ( 36.1627,  -86.7816),
    "Boca Raton":         ( 26.3587,  -80.0831),
    "New Orleans":        ( 29.9511,  -90.0715),
    "Forest Hills":       ( 40.7198,  -73.8448),
    "Philadelphia":       ( 39.9526,  -75.1652),
    "Princeton":          ( 40.3573,  -74.6672),
    "Washington DC":      ( 38.9072,  -77.0369),
    # Europe
    "Antwerp":            ( 51.2194,    4.4025),
    "Vienna":             ( 48.2082,   16.3738),
    "Leipzig":            ( 51.3397,   12.3731),
    "Liege":              ( 50.6292,    5.5797),
    "Sopot":              ( 54.4418,   18.5601),
    "Istanbul":           ( 41.0082,   28.9784),
    "Istanbul Cup":       ( 41.0082,   28.9784),
    "St. Petersburg":     ( 59.9343,   30.3351),
    "Katowice":           ( 50.2649,   19.0238),
    "Biel":               ( 47.1368,    7.2467),
    "Gstaad":             ( 46.4750,    7.2861),
    "Warsaw":             ( 52.2297,   21.0122),
    "Athens":             ( 37.9838,   23.7275),
    "Stockholm":          ( 59.3293,   18.0686),
    "Hannover":           ( 52.3759,    9.7320),
    "Zurich Open":        ( 47.3769,    8.5417),
    "Poitiers":           ( 46.5802,    0.3404),
    "Limoges":            ( 45.8315,    1.2578),
    "Nantes":             ( 47.2184,   -1.5536),
    "Metz":               ( 49.1193,    6.1757),
    "Angers":             ( 47.4784,   -0.5632),
    "Rosmalen":           ( 51.7134,    5.3535),
    "Bol":                ( 43.2614,   16.6554),
    "Jurmala":            ( 56.9681,   23.7703),
    "Nurnberg":           ( 49.4521,   11.0767),
    "Nuremberg":          ( 49.4521,   11.0767),
    "Rabat":              ( 34.0209,   -6.8416),
    "Makarska":           ( 43.2968,   17.0183),
    "Iasi":               ( 47.1585,   27.6014),
    "Courmayeur":         ( 45.7917,    6.9681),
    "Florence":           ( 43.7696,   11.2558),
    "Lucerne":            ( 47.0502,    8.3093),
    "Genova":             ( 44.4056,    8.9463),
    "Marseille":          ( 43.2965,    5.3698),
    "Bologna":            ( 44.4949,   11.3426),
    "Bayonne":            ( 43.4929,   -1.4748),
    "Salzburg":           ( 47.8095,   13.0550),
    "Kitzbuhel":          ( 47.4462,   12.3914),
    "Kitzbühel":          ( 47.4462,   12.3914),
    "Brighton":           ( 50.8225,   -0.1372),
    "Waikoloa":           ( 19.9244,  -155.8612),
    "Palisades Park":     ( 40.8462,  -73.9976),
    # Asia / Oceania
    "Taipei":             ( 25.0330,  121.5654),
    "Jakarta":            ( -6.2088,  106.8456),
    "Kuala Lumpur":       (  3.1390,  101.6869),
    "Bali":               ( -8.3405,  115.0920),
    "Surabaya":           ( -7.2575,  112.7521),
    "Bangalore":          ( 12.9716,   77.5946),
    "Hyderabad":          ( 17.3850,   78.4867),
    "Kolkata":            ( 22.5726,   88.3639),
    "Calcutta":           ( 22.5726,   88.3639),
    "Fukuoka":            ( 33.5904,  130.4017),
    "Makati City":        ( 14.5547,  121.0244),
    "Fes":                ( 34.0331,   -5.0003),
    "Hochiminh City":     ( 10.8231,  106.6297),
    "Sharm El Sheikh":    ( 27.9158,   34.3300),
    "Canberra":           (-35.2809,  149.1300),
    # Americas (additional)
    "Cali":               (  3.4516,  -76.5320),
    "Rio de Janeiro":     (-22.9068,  -43.1729),
    "Sao Paulo":          (-23.5505,  -46.6333),
    "Caracas":            ( 10.4806,  -66.9036),
    "Buenos Aires":       (-34.6037,  -58.3816),
    # WTA Year-End / Tour Championships
    "WTA Championships":  ( 41.0082,   28.9784),  # Istanbul 2010-2013
    "WTA Tour Championships": (40.7501, -73.8496), # New York (varies by year)
    # Taranto (Italian clay tournament)
    "Taranto":            ( 40.4643,   17.2470),
    # Additional common tournament name variants
    "Doha Open":          ( 25.2854,   51.5310),
    "Dubai Open":         ( 25.2048,   55.2708),
    "Dubai Duty Free":    ( 25.2048,   55.2708),
    "Dubai Tennis Championships": (25.2048, 55.2708),
    "Sydney Olympic Park": (-33.8488, 151.0694),
    "Tokyo (Pan Pacific)": (35.6762, 139.6503),
    "Osaka (Pan Pacific)": (34.6937, 135.5023),
    "Beijing (China Open)": (39.9984, 116.4644),
    "Rio Open":           (-22.9068,  -43.1729),
    "Acapulco Open":      ( 16.8531,  -99.8237),
    "Charleston (Family Circle)": (32.7765, -79.9311),
    "Family Circle Cup":  ( 32.7765,  -79.9311),
    "Volvo Open":         ( 32.7765,  -79.9311),  # Charleston
    "Peking":             ( 39.9042,  116.4074),
    "Stoke":              ( 53.0027,   -2.1794),
    "Midland":            ( 52.5117,   -2.0831),
    "Quebec":             ( 46.8139,  -71.2080),
    "Lexington":          ( 38.0406,  -84.5037),
    "Nottingham Open":    ( 52.9548,   -1.1581),
    "Birmingham Classic": ( 52.4862,   -1.8904),
    "Eastbourne WTA":     ( 50.7692,    0.2810),
    "Rosmalen Open":      ( 51.7134,    5.3535),
    "Porsche Grand Prix": ( 48.7758,    9.1829),  # Stuttgart
    "Ladies Linz":        ( 48.3069,   14.2858),
    "Generali Ladies Linz": (48.3069, 14.2858),
    "Kremlin Cup Moscow": ( 55.7558,   37.6173),
    "St. Petersburg Ladies Trophy": (59.9343, 30.3351),
    "Petersburg":         ( 59.9343,   30.3351),
    "Strasbourg International": (48.5734, 7.7521),
    "Pan Pacific Open Tokyo": (35.6762, 139.6503),
    "Korean Open":        ( 37.5665,  126.9780),
    "Thailand Open":      ( 12.9236,  100.8825),  # Pattaya
    "China Open Beijing": ( 39.9984,  116.4644),
    "Guangzhou Open":     ( 23.1291,  113.2644),
    "Japan Open":         ( 35.6762,  139.6503),  # Tokyo
    "Japan Open Tokyo":   ( 35.6762,  139.6503),
    "Hansol Korea Open":  ( 37.5665,  126.9780),
    "Bogota WTA":         (  4.7110,  -74.0721),
    "Copa Colsanitas":    (  4.7110,  -74.0721),  # Bogota
    "Abierto de Monterrey": (25.6866, -100.3161),
    "Monterrey WTA":      ( 25.6866, -100.3161),
    "Abierto Zapopan":    ( 20.7167, -103.4000),  # Guadalajara area
    "Zapopan":            ( 20.7167, -103.4000),
    # Fed Cup / Billie Jean King Cup (common host cities)
    # Fed Cup has many different host venues, so we skip those
    # Additional tournament name variants found in data
    "Tokyo (Ariake)":     ( 35.6762,  139.6503),
    "Canberra International": (-35.2809, 149.1300),
    "Tenerife Ladies Open": (28.1235, -15.4363),
    "Monastir Open":      ( 35.7643,   10.8113),
    "Shenzhen Open":      ( 22.5431,  114.0579),
    "Zhuhai Open":        ( 22.2710,  113.5767),
    "Tianjin Open":       ( 39.1336,  117.2054),
    "Lyon Open":          ( 45.7640,    4.8357),
    "Lausanne Open":      ( 46.5197,    6.6323),
    "Palermo Open":       ( 38.1157,   13.3615),
    "Palermo International": (38.1157, 13.3615),
    "Budapest Open":      ( 47.4979,   19.0402),
    "Bucharest Open":     ( 44.4268,   26.1025),
    "Prague Open":        ( 50.0755,   14.4378),
    "Guadalajara 2":      ( 20.6597, -103.3496),
    "San Diego Open":     ( 32.7157, -117.1611),
    "Cleveland Open":     ( 41.4993,  -81.6944),
    "Chennai":            ( 13.0827,   80.2707),
    "Chennai Open":       ( 13.0827,   80.2707),
    "New York":           ( 40.7501,  -73.8496),
    "Bronx":              ( 40.8448,  -73.8648),
    "Bronx Open":         ( 40.8448,  -73.8648),
    "Nottingham 2":       ( 52.9548,   -1.1581),
    "Eastbourne 2":       ( 50.7692,    0.2810),
    "Hong Kong Tennis Open": (22.3193, 114.1694),
    "Jiangxi Open":       ( 28.6820,  115.8579),  # Nanchang
    "Hengqin Life WTA Elite Trophy Zhuhai": (22.2710, 113.5767),
    "Wuhan WTA":          ( 30.5928,  114.3055),
    "Tallinn Open":       ( 59.4370,   24.7536),
    "Seoul Open":         ( 37.5665,  126.9780),
    "Thailand Open Hua Hin": (12.5684, 99.9577),
    "Abu Dhabi WTA":      ( 24.4539,   54.3773),
    "Australian Open 2":  (-37.8210,  144.9788),
    "Olympic Games":      ( 48.8566,    2.3522),  # Paris 2024 (varies)
    "Singles Olympic":    ( 48.8566,    2.3522),  # Paris 2024 (varies)
}

# ---------------------------------------------------------------------------
# Cache management
# ---------------------------------------------------------------------------

DATA_DIR = Path(__file__).parent.parent / "data"
CACHE_FILE = DATA_DIR / "weather_cache.json"


def _load_cache() -> dict:
    """Load the weather cache from disk, returning empty dict if not found."""
    if CACHE_FILE.exists():
        with open(CACHE_FILE, "r") as f:
            try:
                return json.load(f)
            except json.JSONDecodeError:
                return {}
    return {}


def _save_cache(cache: dict) -> None:
    """Persist the weather cache to disk."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(CACHE_FILE, "w") as f:
        json.dump(cache, f)


# ---------------------------------------------------------------------------
# Open-Meteo API
# ---------------------------------------------------------------------------

_OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
_DAILY_VARS = (
    "temperature_2m_max,"
    "temperature_2m_min,"
    "precipitation_sum,"
    "windspeed_10m_max,"
    "relative_humidity_2m_max"
)

_REQUEST_DELAY = 1.1   # seconds between requests (respects rate limits)
_MAX_RETRIES   = 3
_RETRY_DELAY   = 5.0   # seconds between retries on failure


def _fetch_one(lat: float, lon: float, date_str: str) -> dict | None:
    """Fetch one day of weather for (lat, lon) on date_str (YYYY-MM-DD).

    Returns a dict with the daily values, or None on failure.
    """
    params = urllib.parse.urlencode({
        "latitude":  lat,
        "longitude": lon,
        "start_date": date_str,
        "end_date":   date_str,
        "daily":      _DAILY_VARS,
        "timezone":   "UTC",
    })
    url = f"{_OPEN_METEO_URL}?{params}"

    for attempt in range(_MAX_RETRIES):
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                data = json.loads(resp.read().decode())
            daily = data.get("daily", {})
            # Each variable is a list with one entry (one day requested)
            return {
                "temperature_max": (daily.get("temperature_2m_max")     or [None])[0],
                "temperature_min": (daily.get("temperature_2m_min")     or [None])[0],
                "precipitation":   (daily.get("precipitation_sum")      or [None])[0],
                "windspeed_max":   (daily.get("windspeed_10m_max")      or [None])[0],
                "humidity_max":    (daily.get("relative_humidity_2m_max") or [None])[0],
            }
        except urllib.error.HTTPError as e:
            if e.code == 429:  # rate-limited
                time.sleep(_RETRY_DELAY * (attempt + 1))
            else:
                # Non-recoverable HTTP error
                return None
        except Exception:
            if attempt < _MAX_RETRIES - 1:
                time.sleep(_RETRY_DELAY)
            else:
                return None
    return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def fetch_weather_for_tournaments(matches_df: pd.DataFrame) -> pd.DataFrame:
    """Fetch historical weather for each unique (tournament, date) in matches_df.

    Uses Open-Meteo Archive API (free, no key required).  Results are cached
    to data/weather_cache.json so repeated calls are fast.

    Args:
        matches_df: DataFrame with at least ``tourney_name``, ``tourney_id``,
                    and ``tourney_date`` columns (tourney_date may be a
                    datetime or an int in YYYYMMDD format).

    Returns:
        DataFrame with columns:
            tourney_id, tourney_date, temperature_max, temperature_min,
            precipitation, windspeed_max, humidity_max
        One row per unique (tourney_id, tourney_date) pair.
        Weather columns are NaN when the venue is unknown or the API fails.
    """
    df = matches_df.copy()

    # Normalise tourney_date to datetime
    if not pd.api.types.is_datetime64_any_dtype(df["tourney_date"]):
        df["tourney_date"] = pd.to_datetime(df["tourney_date"], format="%Y%m%d")

    # Unique combos we need weather for
    combos = (
        df[["tourney_id", "tourney_name", "tourney_date"]]
        .drop_duplicates(subset=["tourney_id", "tourney_date"])
        .copy()
    )

    cache = _load_cache()
    cache_dirty = False

    rows = []
    last_request_time = 0.0

    for _, row in combos.iterrows():
        t_id    = row["tourney_id"]
        t_name  = row["tourney_name"]
        t_date  = row["tourney_date"]
        date_str = pd.Timestamp(t_date).strftime("%Y-%m-%d")

        cache_key = f"{t_id}|{date_str}"

        if cache_key in cache:
            weather_data = cache[cache_key]
        else:
            coords = VENUE_COORDS.get(t_name)
            if coords is None:
                # Unknown venue — store None sentinel so we don't retry
                weather_data = None
                cache[cache_key] = None
                cache_dirty = True
            else:
                lat, lon = coords
                # Rate limiting
                elapsed = time.monotonic() - last_request_time
                if elapsed < _REQUEST_DELAY:
                    time.sleep(_REQUEST_DELAY - elapsed)

                weather_data = _fetch_one(lat, lon, date_str)
                last_request_time = time.monotonic()

                cache[cache_key] = weather_data
                cache_dirty = True

        if weather_data is not None:
            rows.append({
                "tourney_id":       t_id,
                "tourney_date":     t_date,
                "temperature_max":  weather_data.get("temperature_max"),
                "temperature_min":  weather_data.get("temperature_min"),
                "precipitation":    weather_data.get("precipitation"),
                "windspeed_max":    weather_data.get("windspeed_max"),
                "humidity_max":     weather_data.get("humidity_max"),
            })
        else:
            rows.append({
                "tourney_id":       t_id,
                "tourney_date":     t_date,
                "temperature_max":  np.nan,
                "temperature_min":  np.nan,
                "precipitation":    np.nan,
                "windspeed_max":    np.nan,
                "humidity_max":     np.nan,
            })

    if cache_dirty:
        _save_cache(cache)

    weather_df = pd.DataFrame(rows)
    weather_df["tourney_date"] = pd.to_datetime(weather_df["tourney_date"])
    return weather_df.reset_index(drop=True)


def add_weather_features(matches_df: pd.DataFrame) -> pd.DataFrame:
    """Merge weather data onto the matches DataFrame.

    Calls fetch_weather_for_tournaments internally and left-joins the result
    onto matches by (tourney_id, tourney_date).  Rows with unknown venues or
    failed API calls will have NaN weather columns.

    Args:
        matches_df: Standard WTA matches DataFrame (output of load_matches).

    Returns:
        Copy of matches_df with additional columns:
            temperature_max, temperature_min, precipitation,
            windspeed_max, humidity_max
    """
    df = matches_df.copy()

    # Normalise tourney_date to datetime for consistent merging
    if not pd.api.types.is_datetime64_any_dtype(df["tourney_date"]):
        df["tourney_date"] = pd.to_datetime(df["tourney_date"], format="%Y%m%d")

    weather_df = fetch_weather_for_tournaments(df)

    merged = df.merge(
        weather_df,
        on=["tourney_id", "tourney_date"],
        how="left",
    )
    return merged.reset_index(drop=True)
