"""
embed.py — Pull gold-layer tables from Postgres, convert rows to text chunks,
embed via Ollama (nomic-embed-text), and upsert into Pinecone.

Run:
    python3 src/embed.py
"""

import logging
import requests
from sqlalchemy import create_engine, text
from pinecone import Pinecone, ServerlessSpec
from config import (
    DB_URL, PINECONE_API_KEY, PINECONE_INDEX_NAME,
    PINECONE_DIMENSION, PINECONE_METRIC, PINECONE_CLOUD, PINECONE_REGION,
    OLLAMA_BASE_URL, EMBED_MODEL,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pinecone setup
# ---------------------------------------------------------------------------

def get_or_create_index(pc: Pinecone):
    existing = [i.name for i in pc.list_indexes()]
    if PINECONE_INDEX_NAME not in existing:
        log.info(f"Creating Pinecone index '{PINECONE_INDEX_NAME}'...")
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=PINECONE_DIMENSION,
            metric=PINECONE_METRIC,
            spec=ServerlessSpec(cloud=PINECONE_CLOUD, region=PINECONE_REGION),
        )
        log.info("Index created.")
    else:
        log.info(f"Index '{PINECONE_INDEX_NAME}' already exists.")
    return pc.Index(PINECONE_INDEX_NAME)


# ---------------------------------------------------------------------------
# Embedding via Ollama
# ---------------------------------------------------------------------------

def embed(text: str) -> list[float]:
    resp = requests.post(
        f"{OLLAMA_BASE_URL}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text},
    )
    resp.raise_for_status()
    return resp.json()["embedding"]


# ---------------------------------------------------------------------------
# Row → text chunk converters
# ---------------------------------------------------------------------------

def daily_trips_to_text(row) -> str:
    return (
        f"On {row.trip_date}, there were {row.trip_count:,} taxi trips in NYC. "
        f"Total revenue was ${row.total_revenue:,.2f}, average fare was ${row.avg_fare:.2f}, "
        f"and average total amount was ${row.avg_total_amount:.2f}."
    )


def zone_demand_to_text(row) -> str:
    return (
        f"Pickup zone {row.pickup_location_id} had {row.trip_count:,} trips, "
        f"ranking #{row.demand_rank} by demand across all NYC taxi zones."
    )


HOUR_LABELS = {
    0: "midnight", 1: "1am", 2: "2am", 3: "3am", 4: "4am", 5: "5am",
    6: "6am", 7: "7am", 8: "8am", 9: "9am", 10: "10am", 11: "11am",
    12: "noon", 13: "1pm", 14: "2pm", 15: "3pm", 16: "4pm", 17: "5pm",
    18: "6pm", 19: "7pm", 20: "8pm", 21: "9pm", 22: "10pm", 23: "11pm",
}

def peak_hours_to_text(row) -> str:
    label = HOUR_LABELS.get(row.hour_of_day, f"{row.hour_of_day}:00")
    return (
        f"At {label} (hour {row.hour_of_day}:00), NYC taxis averaged {row.trip_count:,} trips, "
        f"with an average total amount of ${row.avg_total_amount:.2f} "
        f"and average trip duration of {row.avg_trip_duration_mins:.1f} minutes."
    )


def weather_to_text(row) -> str:
    raining = "raining" if row.is_raining else "not raining"
    windy = "windy" if row.is_windy else "not windy"
    return (
        f"On {row.weather_date}, the weather in NYC was {raining} and {windy}. "
        f"Temperature was {row.temperature_f:.1f}°F, "
        f"precipitation was {row.precipitation_mm:.2f}mm, "
        f"wind speed was {row.windspeed_kmh:.1f} km/h."
    )


# ---------------------------------------------------------------------------
# Load + embed + upsert per table
# ---------------------------------------------------------------------------

def process_table(conn, index, query: str, id_prefix: str, to_text_fn, batch_size=100):
    rows = conn.execute(text(query)).fetchall()
    log.info(f"[{id_prefix}] {len(rows)} rows loaded.")

    vectors = []
    for i, row in enumerate(rows):
        chunk = to_text_fn(row)
        vector = embed(chunk)
        vectors.append({
            "id": f"{id_prefix}_{i}",
            "values": vector,
            "metadata": {"text": chunk, "source": id_prefix},
        })

        if len(vectors) >= batch_size:
            index.upsert(vectors=vectors)
            log.info(f"[{id_prefix}] Upserted batch of {len(vectors)}.")
            vectors = []

    if vectors:
        index.upsert(vectors=vectors)
        log.info(f"[{id_prefix}] Upserted final batch of {len(vectors)}.")


def upsert_summary_chunks(conn, index):
    """Add hand-crafted summary chunks for ranking questions."""

    summaries = []

    # Top 10 zones by demand
    rows = conn.execute(text("""
        SELECT pickup_location_id, trip_count, demand_rank
        FROM staging.gold_zone_demand
        ORDER BY demand_rank
        LIMIT 10
    """)).fetchall()
    top_zones = ", ".join(f"zone {r.pickup_location_id} ({r.trip_count:,} trips)" for r in rows)
    summaries.append(f"The top 10 highest demand pickup zones in NYC are: {top_zones}. Zone {rows[0].pickup_location_id} has the highest demand with {rows[0].trip_count:,} trips.")

    # Top 5 hours by trip count
    rows = conn.execute(text("""
        SELECT hour_of_day, trip_count
        FROM staging.gold_peak_hours
        ORDER BY trip_count DESC
        LIMIT 5
    """)).fetchall()
    top_hours = ", ".join(f"{r.hour_of_day}:00 ({r.trip_count:,} trips)" for r in rows)
    summaries.append(f"The busiest hours for NYC taxi trips are: {top_hours}. Hour {rows[0].hour_of_day}:00 is the peak hour.")

    # Busiest and slowest days
    rows = conn.execute(text("""
        SELECT trip_date, trip_count, total_revenue
        FROM staging.gold_daily_trips
        ORDER BY trip_count DESC
        LIMIT 3
    """)).fetchall()
    top_days = ", ".join(f"{r.trip_date} ({r.trip_count:,} trips, ${r.total_revenue:,.2f} revenue)" for r in rows)
    summaries.append(f"The busiest days for NYC taxi trips were: {top_days}.")

    vectors = []
    for i, text_chunk in enumerate(summaries):
        vectors.append({
            "id": f"summary_{i}",
            "values": embed(text_chunk),
            "metadata": {"text": text_chunk, "source": "summary"},
        })
    index.upsert(vectors=vectors)
    log.info(f"[summary] Upserted {len(vectors)} summary chunks.")


def run():
    pc = Pinecone(api_key=PINECONE_API_KEY)
    index = get_or_create_index(pc)
    engine = create_engine(DB_URL)

    with engine.connect() as conn:
        process_table(
            conn, index,
            query="SELECT trip_date, trip_count, total_revenue, avg_fare, avg_total_amount FROM staging.gold_daily_trips",
            id_prefix="daily",
            to_text_fn=daily_trips_to_text,
        )
        process_table(
            conn, index,
            query="SELECT pickup_location_id, trip_count, demand_rank FROM staging.gold_zone_demand",
            id_prefix="zone",
            to_text_fn=zone_demand_to_text,
        )
        process_table(
            conn, index,
            query="SELECT hour_of_day, trip_count, avg_trip_duration_mins, avg_total_amount FROM staging.gold_peak_hours",
            id_prefix="hour",
            to_text_fn=peak_hours_to_text,
        )
        process_table(
            conn, index,
            query="""
                SELECT
                    weather_date,
                    ROUND(AVG(temperature_f)::numeric, 1) AS temperature_f,
                    ROUND(SUM(precipitation_mm)::numeric, 2) AS precipitation_mm,
                    ROUND(AVG(windspeed_kmh)::numeric, 1) AS windspeed_kmh,
                    BOOL_OR(is_raining) AS is_raining,
                    BOOL_OR(is_windy) AS is_windy
                FROM weather.stg_weather_hourly
                GROUP BY weather_date
                ORDER BY weather_date
            """,
            id_prefix="weather",
            to_text_fn=weather_to_text,
        )

        upsert_summary_chunks(conn, index)

    log.info("All tables embedded and upserted into Pinecone.")


if __name__ == "__main__":
    run()
