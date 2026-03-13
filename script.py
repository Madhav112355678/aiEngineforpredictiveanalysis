import pandas as pd
import numpy as np

np.random.seed(42)
N = 500
rows = []

schemes = ["pension","income_cert","caste_cert","driving_license","pm_awas"]

for _ in range(N):
    scheme = np.random.choice(schemes)
    reasons = []

    if scheme == "pension":
        age    = np.random.randint(40, 80)
        income = np.random.randint(50000, 500000)
        if age < 60:   reasons.append("age_too_low")
        if income > 300000: reasons.append("income_too_high")

    elif scheme == "income_cert":
        age    = np.random.randint(18, 65)
        income = np.random.randint(30000, 800000)

    elif scheme == "caste_cert":
        age    = np.random.randint(16, 60)
        income = np.random.randint(20000, 400000)

    elif scheme == "driving_license":
        age    = np.random.randint(14, 45)
        income = 0
        if age < 18: reasons.append("age_too_low")

    else:  # pm_awas
        age    = np.random.randint(21, 60)
        income = np.random.randint(100000, 900000)
        if income > 600000: reasons.append("income_too_high")

    aadhaar_ok             = np.random.choice([1,1,1,0])  # 75% ok
    docs_complete          = np.random.choice([1,1,0])    # 67% complete
    dob_match              = np.random.choice([1,1,1,0])  # 75% match
    income_cert_valid      = np.random.choice([1,1,0])    # 67% valid
    address_in_jurisdiction= np.random.choice([1,1,1,0])  # 75% ok
    caste_match            = np.random.choice([1,1,1,0])  # 75% ok
    owns_house             = np.random.choice([0,0,0,1])  # 25% own house
    blood_group_ok         = np.random.choice([1,1,1,0])  # 75% ok

    if not aadhaar_ok:      reasons.append("aadhaar_invalid")
    if not docs_complete:   reasons.append("missing_docs")
    if not dob_match:       reasons.append("dob_mismatch")
    if not income_cert_valid: reasons.append("income_cert_expired")
    if not address_in_jurisdiction: reasons.append("wrong_jurisdiction")
    if scheme == "pm_awas" and owns_house: reasons.append("owns_house")

    rejected = 1 if reasons else 0

    rows.append({
        "scheme": scheme, "age": age, "income": income,
        "aadhaar_ok": aadhaar_ok, "docs_complete": docs_complete,
        "dob_match": dob_match, "income_cert_valid": income_cert_valid,
        "address_in_jurisdiction": address_in_jurisdiction,
        "caste_match": caste_match, "owns_house": owns_house,
        "blood_group_ok": blood_group_ok,
        "rejected": rejected,
        "rejection_reason": "|".join(reasons)
    })

df = pd.DataFrame(rows)
df.to_csv("rejections.csv", index=False)
print(f"Generated {N} rows — {df.rejected.sum()} rejections ({df.rejected.mean():.0%})")
print(df.groupby("scheme")["rejected"].mean().round(2))