"""Static reference data used by the existing warehouse ETL."""

from __future__ import annotations


PARTNER_REFERENCE = {
    "Airtel": {
        "partner_code": "AIRTEL",
        "market_share": 33.00,
        "technology": "4G/5G",
        "hq_city": "Gurugram",
        "founded_year": 1995,
        "is_active": True,
    },
    "BSNL": {
        "partner_code": "BSNL",
        "market_share": 8.00,
        "technology": "3G/4G",
        "hq_city": "New Delhi",
        "founded_year": 2000,
        "is_active": True,
    },
    "Jio": {
        "partner_code": "JIO",
        "market_share": 40.00,
        "technology": "4G/5G",
        "hq_city": "Mumbai",
        "founded_year": 2016,
        "is_active": True,
    },
    "Vi": {
        "partner_code": "VI",
        "market_share": 19.00,
        "technology": "4G/5G",
        "hq_city": "Mumbai",
        "founded_year": 2018,
        "is_active": True,
    },
}


STATE_TO_REGION = {
    "Andhra Pradesh": "South",
    "Arunachal Pradesh": "North East",
    "Assam": "North East",
    "Bihar": "East",
    "Chhattisgarh": "Central",
    "Goa": "West",
    "Gujarat": "West",
    "Haryana": "North",
    "Himachal Pradesh": "North",
    "Jharkhand": "East",
    "Karnataka": "South",
    "Kerala": "South",
    "Madhya Pradesh": "Central",
    "Maharashtra": "West",
    "Manipur": "North East",
    "Meghalaya": "North East",
    "Mizoram": "North East",
    "Nagaland": "North East",
    "Odisha": "East",
    "Punjab": "North",
    "Rajasthan": "North",
    "Sikkim": "North East",
    "Tamil Nadu": "South",
    "Telangana": "South",
    "Tripura": "North East",
    "Uttar Pradesh": "North",
    "Uttarakhand": "North",
    "West Bengal": "East",
    "California": "West",
    "Texas": "South",
    "New York": "North East",
}


def get_partner_reference(name: str) -> dict:
    normalized = str(name).strip()
    return PARTNER_REFERENCE.get(normalized, {
        "partner_code": normalized.upper()[:10],
        "market_share": None,
        "technology": "Unknown",
        "hq_city": "Unknown",
        "founded_year": None,
        "is_active": True,
    })


def get_region_for_state(state: str) -> str:
    return STATE_TO_REGION.get(str(state).strip(), "Unknown")
