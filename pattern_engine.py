import re

PATTERNS = {
    "aadhaar": {
        "regex": r"^\d{12}$",
        "error_en": "Aadhaar must be exactly 12 digits",
        "error_hi": "आधार बिल्कुल 12 अंकों का होना चाहिए"
    },
    "phone": {
        "regex": r"^[6-9]\d{9}$",
        "error_en": "Phone must be 10 digits starting with 6-9",
        "error_hi": "फ़ोन नंबर 10 अंकों का होना चाहिए और 6-9 से शुरू होना चाहिए"
    },
    "dob": {
        "regex": r"^\d{2}/\d{2}/\d{4}$",
        "error_en": "Date of birth must be in DD/MM/YYYY format",
        "error_hi": "जन्म तिथि DD/MM/YYYY प्रारूप में होनी चाहिए"
    },
    "pincode": {
        "regex": r"^\d{6}$",
        "error_en": "Pincode must be exactly 6 digits",
        "error_hi": "पिनकोड बिल्कुल 6 अंकों का होना चाहिए"
    }
}


def check_patterns(fields: dict) -> list:
    """
    Run regex pattern checks on known field types.
    Returns list of error dicts with field, error_en, error_hi.
    """
    errors = []

    for field_name, config in PATTERNS.items():
        if field_name not in fields:
            continue

        value = str(fields[field_name])

        # Regex match
        if not re.match(config["regex"], value):
            errors.append({
                "field": field_name,
                "error_en": config["error_en"],
                "error_hi": config["error_hi"]
            })
            continue  # skip further checks for this field if regex fails

        # Aadhaar-specific: reject repeated digits like 111111111111
        if field_name == "aadhaar":
            if len(set(value)) == 1:
                errors.append({
                    "field": "aadhaar",
                    "error_en": "Aadhaar cannot be all repeated digits",
                    "error_hi": "आधार में सभी अंक एक जैसे नहीं हो सकते"
                })

    return errors