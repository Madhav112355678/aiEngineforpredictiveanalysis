import json
import os
import re

RULES_FILE = os.path.join(os.path.dirname(__file__), "rules.json")
with open(RULES_FILE, "r", encoding="utf-8") as f:
    RULES = json.load(f)


def validate(scheme: str, fields: dict) -> list:
    """
    Validate form fields against the rules for a given scheme.
    Returns a list of error dicts with error_en and error_hi.
    """
    errors = []

    if scheme not in RULES:
        errors.append({
            "error_en": f"Unknown scheme: {scheme}",
            "error_hi": f"अज्ञात योजना: {scheme}"
        })
        return errors

    scheme_rules = RULES[scheme]
    field_rules = scheme_rules.get("fields", scheme_rules)  # support both formats

    for field_name, value in fields.items():
        rule = field_rules.get(field_name)
        if not rule:
            continue

        # Number checks — min and max
        if rule.get("type") == "number":
            try:
                num_val = float(value)
            except (ValueError, TypeError):
                errors.append({
                    "field": field_name,
                    "error_en": f"{field_name} must be a valid number",
                    "error_hi": f"{field_name} एक मान्य संख्या होनी चाहिए"
                })
                continue
            if "min" in rule and num_val < rule["min"]:
                errors.append({
                    "field": field_name,
                    "error_en": rule["error_en"],
                    "error_hi": rule["error_hi"]
                })
            if "max" in rule and num_val > rule["max"]:
                errors.append({
                    "field": field_name,
                    "error_en": rule["error_en"],
                    "error_hi": rule["error_hi"]
                })

        # String checks — exact length
        if rule.get("type") == "string":
            str_val = str(value)
            if "length" in rule and len(str_val) != rule["length"]:
                errors.append({
                    "field": field_name,
                    "error_en": rule["error_en"],
                    "error_hi": rule["error_hi"]
                })

            # Regex pattern if defined
            if "pattern" in rule and not re.match(rule["pattern"], str_val):
                errors.append({
                    "field": field_name,
                    "error_en": rule.get("pattern_error_en", f"{field_name} format is invalid"),
                    "error_hi": rule.get("pattern_error_hi", f"{field_name} प्रारूप अमान्य है")
                })

    return errors