"""Domain constants, language mappings, crop aliases, and safety thresholds."""

from __future__ import annotations

SUPPORTED_LANGUAGES = ("te", "en")

LANGUAGE_LABELS = {
    "te": "Telugu",
    "en": "English",
}

DEFAULT_TTS_VOICES = {
    "te": "te-IN-ShrutiNeural",
    "te_male": "te-IN-MohanNeural",
    "en": "en-IN-NeerjaNeural",
    "en_male": "en-IN-PrabhatNeural",
}

# Maps Telugu script & Romanized Telugu (Tanglish) crop names to canonical English crop names
CROP_ALIASES: dict[str, str] = {
    # Tomato
    "tomato": "Tomato",
    "tomatoes": "Tomato",
    "tamata": "Tomato",
    "tamatolu": "Tomato",
    "టమాటా": "Tomato",
    "టమోటా": "Tomato",
    "టమాటో": "Tomato",
    # Paddy / Rice
    "paddy": "Paddy",
    "rice": "Paddy",
    "vari": "Paddy",
    "dhanyam": "Paddy",
    "వరి": "Paddy",
    "ధాన్యం": "Paddy",
    # Chilli
    "chilli": "Chilli",
    "chillies": "Chilli",
    "mirchi": "Chilli",
    "mirapa": "Chilli",
    "mirapakaya": "Chilli",
    "మిరప": "Chilli",
    "మిరపకాయ": "Chilli",
    "మిర్చి": "Chilli",
    # Cotton
    "cotton": "Cotton",
    "patti": "Cotton",
    "పత్తి": "Cotton",
    # Onion
    "onion": "Onion",
    "onions": "Onion",
    "ullipaya": "Onion",
    "ulli": "Onion",
    "ఉల్లిపాయ": "Onion",
    "ఉల్లి": "Onion",
    # Maize
    "maize": "Maize",
    "corn": "Maize",
    "mokkajonna": "Maize",
    "మొక్కజొన్న": "Maize",
    # Groundnut
    "groundnut": "Groundnut",
    "peanut": "Groundnut",
    "verusenaga": "Groundnut",
    "వేరుశెనగ": "Groundnut",
    # Turmeric
    "turmeric": "Turmeric",
    "pasupu": "Turmeric",
    "పసుపు": "Turmeric",
    # Potato
    "potato": "Potato",
    "potatoes": "Potato",
    "bangaladumpa": "Potato",
    "aloo": "Potato",
    "బంగాళాదుంప": "Potato",
    "ఆలూ": "Potato",
    # Brinjal / Eggplant
    "brinjal": "Brinjal",
    "eggplant": "Brinjal",
    "vankaya": "Brinjal",
    "వంకాయ": "Brinjal",
    # Okra / Ladies Finger / Bhindi
    "bhindi": "Bhindi",
    "okra": "Bhindi",
    "ladies finger": "Bhindi",
    "bendakaya": "Bhindi",
    "బెండకాయ": "Bhindi",
    # Green Chilli
    "green chilli": "Green Chilli",
    "green chillies": "Green Chilli",
    "pachimirchi": "Green Chilli",
    "పచ్చిమిర్చి": "Green Chilli",
    # Cabbage & Cauliflower
    "cabbage": "Cabbage",
    "క్యాబేజీ": "Cabbage",
    "cauliflower": "Cauliflower",
    "కాలీఫ్లవర్": "Cauliflower",
    # Bitter Gourd & Bottle Gourd
    "bitter gourd": "Bitter Gourd",
    "kakarakaya": "Bitter Gourd",
    "కాకరకాయ": "Bitter Gourd",
    "bottle gourd": "Bottle Gourd",
    "sorakaya": "Bottle Gourd",
    "సొరకాయ": "Bottle Gourd",
    # Banana
    "banana": "Banana",
    "aratikaya": "Banana",
    "అరటి": "Banana",
    # Carrot
    "carrot": "Carrot",
    "క్యారెట్": "Carrot",
}

# Telugu Unicode block range: U+0C00 to U+0C7F
TELUGU_UNICODE_START = 0x0C00
TELUGU_UNICODE_END = 0x0C7F

# Common Romanized Telugu (Tanglish) words frequently spoken by farmers
TANGLISH_KEYWORDS = {
    "cheyyi", "cheyandi", "cheppu", "cheppandi", "entha", "ela", "ekkuva",
    "takkuva", "polam", "neeru", "neellu", "pettala", "pettandi", "aapeyyi",
    "aapandi", "varsham", "padutunda", "eeroju", "repu", "dhara", "rate",
    "manchi", "labham", "na", "naa", "nenu", "ma", "maa", "ekkada", "kavali",
    "unnaya", "undi", "ledu", "padindi", "on", "off", "choodu",
    "telugu", "gurinchi", "scheme", "pathakam", "rythu", "bharosa",
}
