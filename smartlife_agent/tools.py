import os
import json
import requests as http_requests
import google.auth
from google.cloud import bigquery
from dotenv import load_dotenv

load_dotenv()
MAPS_API_KEY = os.getenv("MAPS_API_KEY", "")

# Direct BigQuery client - more reliable than MCP on Cloud Run
bq_client = bigquery.Client()
PROJECT_ID = bq_client.project
print(f"[BigQuery] Client configured for project: {PROJECT_ID}")

def run_bigquery(query: str) -> dict:
    """Execute a BigQuery SQL query and return results.
    Args:
        query: The SQL query to execute against BigQuery.
    Returns:
        Dictionary with query results including rows and schema.
    """
    try:
        query_job = bq_client.query(query)
        results = query_job.result()
        rows = []
        for row in results:
            rows.append(dict(row))
        return {
            "status": "success",
            "total_rows": len(rows),
            "rows": rows
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}

def search_places(query: str, location_bias: str = "") -> dict:
    """Search for places using Google Maps Places API.
    Args:
        query: Search query like 'restaurants near Koramangala Bangalore'
        location_bias: Optional location to bias results towards
    Returns:
        Dictionary with list of places found
    """
    url = "https://places.googleapis.com/v1/places:searchText"
    headers = {
        "Content-Type": "application/json",
        "X-Goog-Api-Key": MAPS_API_KEY,
        "X-Goog-FieldMask": "places.displayName,places.formattedAddress,places.rating,places.userRatingCount,places.googleMapsUri,places.priceLevel"
    }
    search_query = f"{query} near {location_bias}" if location_bias else query
    body = {"textQuery": search_query, "maxResultCount": 5, "languageCode": "en"}
    try:
        response = http_requests.post(url, headers=headers, json=body, timeout=15)
        response.raise_for_status()
        data = response.json()
        places = []
        for place in data.get("places", []):
            places.append({
                "name": place.get("displayName", {}).get("text", "Unknown"),
                "address": place.get("formattedAddress", "No address"),
                "rating": place.get("rating", "N/A"),
                "total_reviews": place.get("userRatingCount", 0),
                "price_level": place.get("priceLevel", "N/A"),
                "google_maps_link": place.get("googleMapsUri", "")
            })
        return {"status": "success", "places_found": len(places), "places": places}
    except Exception as e:
        return {"status": "error", "message": str(e)}

def get_directions(origin: str, destination: str) -> dict:
    """Get travel directions and estimated travel time between two locations.
    Args:
        origin: Starting location
        destination: Ending location
    Returns:
        Dictionary with route details
    """
    url = "https://routes.googleapis.com/directions/v2:computeRoutes"
    headers = {
        "Content-Type": "application/json",
        "X-Goog-Api-Key": MAPS_API_KEY,
        "X-Goog-FieldMask": "routes.duration,routes.distanceMeters"
    }
    body = {"origin": {"address": origin}, "destination": {"address": destination}, "travelMode": "DRIVE"}
    try:
        response = http_requests.post(url, headers=headers, json=body, timeout=15)
        response.raise_for_status()
        data = response.json()
        routes = data.get("routes", [])
        if routes:
            duration = routes[0].get("duration", "0s").replace("s", "")
            distance = routes[0].get("distanceMeters", 0)
            return {"status": "success", "duration_minutes": round(int(duration) / 60), "distance_km": round(distance / 1000, 1)}
        return {"status": "no_route_found"}
    except Exception as e:
        return {"status": "error", "message": str(e)}
