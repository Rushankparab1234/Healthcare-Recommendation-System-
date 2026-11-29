
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = ROOT / "data" / "synthetic" / "providers.csv"
OUTPUT_PATH = ROOT / "data" / "synthetic" / "providers_v2.csv"
VALIDATION_PATH = ROOT / "outputs" / "providers_v2_validation.csv"

LOCATIONS = [
    "Mumbai",
    "Pune",
    "Bengaluru",
    "Nashik",
    "Nagpur",
]

CONSULTATION_TYPES = [
    "In-person",
    "Video",
    "Hybrid",
    "In-person",
    "Video",
]

LANGUAGE_OPTIONS = [
    "English, Hindi",
    "English, Marathi",
    "Hindi, Marathi",
    "English, Hindi, Marathi",
    "English, Gujarati",
]

EXPERIENCE_YEARS = [3, 7, 11, 15, 19]

CONSULTATION_FEES = [500, 650, 800, 1000, 1300]

AVAILABILITY_PATTERNS = [
    "Weekday mornings",
    "Weekday afternoons",
    "Weekday evenings",
    "Weekend mornings",
    "Weekend afternoons",
]

df = pd.read_csv(INPUT_PATH)

required_columns = {
    "provider_id",
    "name",
    "specialty",
    "location",
    "consultation_type",
    "is_demo",
}

missing_columns = required_columns - set(df.columns)

if missing_columns:
    raise ValueError(
        f"Missing required columns: {sorted(missing_columns)}"
    )

if df["provider_id"].duplicated().any():
    raise ValueError("Duplicate provider IDs found.")

if df["provider_id"].isna().any():
    raise ValueError("Missing provider IDs found.")

if df["specialty"].isna().any():
    raise ValueError("Missing specialties found.")

if not df["is_demo"].astype(str).str.casefold().isin(
    ["true", "1"]
).all():
    raise ValueError(
        "All providers must be marked as demo providers."
    )

specialty_groups = list(df.groupby("specialty", sort=True))

if len(specialty_groups) != 6:
    raise ValueError(
        f"Expected 6 specialties, found {len(specialty_groups)}."
    )

for specialty, group in specialty_groups:
    if len(group) != 5:
        raise ValueError(
            f"{specialty} has {len(group)} providers; expected 5."
        )

# Preserve the original dataset and create a separate v2 copy.
v2 = df.copy()

for specialty_index, (specialty, group) in enumerate(
    specialty_groups
):
    ordered_indices = group.sort_values(
        "provider_id"
    ).index.tolist()

    for position, row_index in enumerate(ordered_indices):

        location_index = (
            position + specialty_index
        ) % 5

        consultation_index = (
            position * 2 + specialty_index
        ) % 5

        language_index = (
            position * 3 + specialty_index
        ) % 5

        experience_index = (
            position + 2 * specialty_index
        ) % 5

        fee_index = (
            position * 2 + 3 * specialty_index
        ) % 5

        availability_index = (
            position * 3 + 2 * specialty_index
        ) % 5

        v2.at[row_index, "location"] = (
            LOCATIONS[location_index]
        )

        v2.at[row_index, "consultation_type"] = (
            CONSULTATION_TYPES[consultation_index]
        )

        v2.at[row_index, "languages"] = (
            LANGUAGE_OPTIONS[language_index]
        )

        v2.at[row_index, "experience_years"] = (
            EXPERIENCE_YEARS[experience_index]
        )

        v2.at[row_index, "consultation_fee_inr"] = (
            CONSULTATION_FEES[fee_index]
        )

        v2.at[row_index, "availability_pattern"] = (
            AVAILABILITY_PATTERNS[availability_index]
        )

# Dataset-level validation.
if len(v2) != len(df):
    raise ValueError("Provider row count changed.")

if set(v2["provider_id"]) != set(df["provider_id"]):
    raise ValueError("Provider IDs changed.")

if v2["provider_id"].duplicated().any():
    raise ValueError("Duplicate provider IDs in v2.")

new_columns = [
    "languages",
    "experience_years",
    "consultation_fee_inr",
    "availability_pattern",
]

if v2[new_columns].isna().any().any():
    raise ValueError("Missing values found in new attributes.")

if not v2["is_demo"].astype(str).str.casefold().isin(
    ["true", "1"]
).all():
    raise ValueError("Demo flags were not preserved.")

# Validate variation within every specialty.
validation_rows = []

for specialty, group in v2.groupby("specialty"):

    row = {
        "specialty": specialty,
        "provider_count": len(group),
    }

    for column in [
        "location",
        "consultation_type",
        "languages",
        "experience_years",
        "consultation_fee_inr",
        "availability_pattern",
    ]:
        row[f"{column}_unique_values"] = (
            group[column].nunique()
        )

    validation_rows.append(row)

validation = pd.DataFrame(validation_rows)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
VALIDATION_PATH.parent.mkdir(parents=True, exist_ok=True)

v2.to_csv(OUTPUT_PATH, index=False)
validation.to_csv(VALIDATION_PATH, index=False)

print("\nSYNTHETIC PROVIDER DATASET V2")
print("-----------------------------")
print("Original providers:", len(df))
print("V2 providers:", len(v2))
print("Unique provider IDs:", v2["provider_id"].nunique())
print("Specialties:", v2["specialty"].nunique())
print("Missing values:", int(v2.isna().sum().sum()))
print("Duplicate provider IDs:", int(
    v2["provider_id"].duplicated().sum()
))

print("\nATTRIBUTE VARIATION BY SPECIALTY")
print("--------------------------------")
print(validation.to_string(index=False))

print("\nVALIDATION")
print("----------")
print("Provider IDs preserved: PASS")
print("Provider count preserved: PASS")
print("All providers marked as demo: PASS")
print("Five providers per specialty: PASS")
print("New attributes populated: PASS")

print("\nSAVED FILES")
print("-----------")
print(OUTPUT_PATH)
print(VALIDATION_PATH)
