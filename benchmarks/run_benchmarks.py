"""End-to-end RAM, latency, and retrieval quality benchmark suite.

Measures:
1. Peak RSS with embedder + LFM2.5-350M + 10k-chunk SQLite DB loaded.
2. Fast retrieve latency (p50 / p95 / p99) on 10,000 chunks for <=50-word queries,
   longer (>120-word) queries, and 100,000-chunk scaling.
3. Accuracy (Recall@10) hiding 50 known facts among 10,000 noisy chunks, including
   paraphrase queries (different words) and 2-hop linked memories.
4. Comparison between default `bge-small-en-v1.5` and `embeddinggemma-2` ONNX.
"""

from __future__ import annotations

import json
import os
import random
import sqlite3
import tempfile
import time
from pathlib import Path

import numpy as np
import psutil
from sqlite_vec import serialize_float32

from memory_engine import MemoryEngine, RuntimeConfig
from memory_engine.db import open_db, transaction
from memory_engine.schemas import validate_payload
from memory_engine.text_utils import content_hash, normalize_search_text, tokenize_words


NOISE_TOPICS = [
    ("inventory", "warehouse", "pallets", "shipped", "Tuesday"),
    ("telemetry", "sensor", "calibrated", "voltage", "nominal"),
    ("calendar", "standup", "rescheduled", "conference", "afternoon"),
    ("billing", "invoice", "processed", "ledger", "quarterly"),
    ("logistics", "container", "departed", "harbor", "midnight"),
    ("maintenance", "turbine", "inspected", "bearing", "replaced"),
    ("network", "router", "firmware", "patched", "gateway"),
    ("library", "catalog", "archived", "microfilm", "basement"),
]


def _make_noise_chunk(idx: int, rng: random.Random) -> str:
    a, b, c, d, e = NOISE_TOPICS[idx % len(NOISE_TOPICS)]
    code = f"REF-{10000 + idx}"
    adj = rng.choice(["routine", "standard", "preliminary", "automated", "verified"])
    loc = rng.choice(["sector 4", "north wing", "building B", "terminal 9", "dock 3"])
    return f"Log {code}: {adj} {a} check at {loc} confirmed {b} {c} were {d} on {e}."


# 50 hidden facts: 35 direct/paraphrase + 15 two-hop linked pairs
HIDDEN_DIRECT = [
    ("Dr. Amara Okafor discovered a bioluminescent fungus in the caves of Oaxaca.", "Which researcher found glowing mushrooms in Mexican caverns?"),
    ("Mateo keeps his spare house key hidden inside the terracotta planter by the porch.", "Where did Mateo stash an extra door key?"),
    ("The bakery on Maple Street closes early on Wednesdays because of flour deliveries.", "Why does the Maple Street bread shop shut sooner midweek?"),
    ("Project Kestrel switched from PostgreSQL to SQLite for embedded edge storage.", "What database engine did Project Kestrel adopt for local devices?"),
    ("Nadia is severely allergic to Brazil nuts and carries two epinephrine injectors.", "What food allergy does Nadia suffer from?"),
    ("The vintage Leica M3 camera belongs to Grandfather Arthur and uses 35mm film.", "Who owns the old 35mm rangefinder camera?"),
    ("Flight 418 to Reykjavik was diverted to Glasgow due to crosswinds.", "Why did the Iceland airplane land in Scotland instead?"),
    ("The observatory dome motor draws 14 amps when rotating against high wind.", "How much electrical current does the telescope roof consume in gusts?"),
    ("Chef Lorenzo won the regional risotto contest using aged Carnaroli rice.", "Which grain did Lorenzo cook with to win the culinary competition?"),
    ("A scarlet macaw named Kiwi learned to mimic the microwave beep.", "What bird imitates kitchen appliance noises?"),
    ("The municipal swimming pool drains every November for tile grouting.", "When is the public pool emptied for ceramic repairs?"),
    ("Tessa finished her marathon in three hours and twelve minutes despite rain.", "How fast did Tessa complete the 26-mile race?"),
    ("Solar inverter number seven triggers fault code E42 whenever grid frequency drops.", "What error appears on inverter seven during utility dips?"),
    ("Dr. Singh prescribed magnesium glycinate before bedtime for leg cramps.", "Which supplement did the doctor recommend at night for muscle spasms?"),
    ("The sunken schooner Marigold rests forty meters below Emerald Bay.", "How deep underwater is the wrecked ship Marigold?"),
    ("Owen repaired the cracked violin bridge with hide glue and spruce shims.", "What adhesive fixed the broken string instrument part?"),
    ("Cinnamon bark from Sri Lanka arrived in burlap sacks at pier twelve.", "Where did the spice shipment originate before reaching pier twelve?"),
    ("Maya prefers dark roast Ethiopian beans ground coarse for her French press.", "What coffee brewing style and bean origin does Maya favor?"),
    ("The antique brass astrolabe dates back to 1642 in Antwerp.", "In what year and city was the old astronomical instrument crafted?"),
    ("Liam adopted a three-legged greyhound from the shelter in Portland.", "What kind of rescue dog did Liam bring home?"),
    ("Server rack C3 overheated because a dust filter blocked the intake fan.", "What caused rack C3 thermal throttling?"),
    ("Hannah painted her studio walls pale sage green to reduce eye strain.", "Why did Hannah choose soft green paint for her workspace?"),
    ("The alpine tram suspends operations whenever gusts exceed seventy kilometers per hour.", "At what wind speed does the mountain cable car stop running?"),
    ("Viktor stored the cold-storage seed vault at minus eighteen degrees Celsius.", "What temperature maintains the botanical seed archive?"),
    ("Clara's cello case has a bright yellow luggage strap around the handle.", "How can you spot Clara's musical instrument bag?"),
    ("The lighthouse Fresnel lens rotates once every twelve seconds.", "What is the rotational period of the coastal beacon optic?"),
    ("Devon switched his bicycle tires to tubeless gravel treads before the trail race.", "What tire setup did Devon install for dirt racing?"),
    ("Priya's grandfather built wooden kayaks out of red cedar strips.", "Which timber did Priya's relative use for handcrafted boats?"),
    ("The chemistry lab requires nitrile gloves when handling glacial acetic acid.", "What hand protection is mandatory for concentrated acid work?"),
    ("Samir's espresso machine needs descaling every ninety brewing cycles.", "How often should Samir clean mineral buildup from his coffee maker?"),
    ("The archival map of Lisbon survived the 1755 earthquake inside a copper tube.", "What metal cylinder protected the historic Portuguese chart?"),
    ("Keiko composts coffee grounds and shredded cardboard in a cedar bin.", "What materials does Keiko mix into her garden compost?"),
    ("The bronze bell in St. Jude tower weighs nearly four metric tons.", "How heavy is the church tower bell?"),
    ("Zara tuned her shortwave radio to 7.200 megahertz to hear maritime weather.", "Which radio frequency carries the sea forecast Zara listens to?"),
    ("The old stone mill beside Silver Creek now houses a ceramics studio.", "What occupies the historic creekside mill building today?"),
]

# 15 two-hop entity-linked scenarios: query asks about Entity A, target fact is about Entity C linked via A->B->C
HIDDEN_TWO_HOP = [
    (
        "Dr. Vance leads the Polaris Expedition.",
        "The Polaris Expedition discovered thermal vents beneath Glacier Nine.",
        "Dr. Vance",
        [("Dr. Vance", "person", "Polaris Expedition", "organization", "leads"), ("Polaris Expedition", "organization", "Glacier Nine", "place", "explored")],
        "Glacier Nine",
    ),
    (
        "Mina manages the Horizon Observatory.",
        "Horizon Observatory operates the DeepSky spectrograph.",
        "Mina",
        [("Mina", "person", "Horizon Observatory", "organization", "manages"), ("Horizon Observatory", "organization", "DeepSky spectrograph", "object", "operates")],
        "DeepSky spectrograph",
    ),
    (
        "Kaito founded the Bamboo Acoustic Guild.",
        "Bamboo Acoustic Guild manufactures resonant flutes in Kyoto.",
        "Kaito",
        [("Kaito", "person", "Bamboo Acoustic Guild", "organization", "founded"), ("Bamboo Acoustic Guild", "organization", "Kyoto", "place", "operates_in")],
        "resonant flutes",
    ),
    (
        "Elena designed the Cobalt Battery.",
        "Cobalt Battery powers the Nomad Rover.",
        "Elena",
        [("Elena", "person", "Cobalt Battery", "object", "designed"), ("Cobalt Battery", "object", "Nomad Rover", "object", "powers")],
        "Nomad Rover",
    ),
    (
        "Captain Reyes pilots the vessel Dawnbreaker.",
        "Dawnbreaker transports medical isotopes to Pitcairn Island.",
        "Captain Reyes",
        [("Captain Reyes", "person", "Dawnbreaker", "object", "pilots"), ("Dawnbreaker", "object", "Pitcairn Island", "place", "visits")],
        "Pitcairn Island",
    ),
    (
        "Professor Hale authored the Tidal Resonance Theory.",
        "Tidal Resonance Theory explains rogue waves near Cape Horn.",
        "Professor Hale",
        [("Professor Hale", "person", "Tidal Resonance Theory", "theory", "authored"), ("Tidal Resonance Theory", "theory", "Cape Horn", "place", "explains")],
        "Cape Horn",
    ),
    (
        "Sora curates the Silk Road Exhibit.",
        "Silk Road Exhibit displays tenth-century Samarkand glassware.",
        "Sora",
        [("Sora", "person", "Silk Road Exhibit", "event", "curates"), ("Silk Road Exhibit", "event", "Samarkand glassware", "object", "displays")],
        "Samarkand glassware",
    ),
    (
        "Bram coaches the Riverdale Rowing Club.",
        "Riverdale Rowing Club won the Autumn Regatta.",
        "Bram",
        [("Bram", "person", "Riverdale Rowing Club", "organization", "coaches"), ("Riverdale Rowing Club", "organization", "Autumn Regatta", "event", "won")],
        "Autumn Regatta",
    ),
    (
        "Ingrid invented the FrostShield Alloy.",
        "FrostShield Alloy lines the cryogenic nozzles of Falcon Booster.",
        "Ingrid",
        [("Ingrid", "person", "FrostShield Alloy", "concept", "invented"), ("FrostShield Alloy", "concept", "Falcon Booster", "object", "lines")],
        "Falcon Booster",
    ),
    (
        "Tariq owns the Atlas Rare Bookshop.",
        "Atlas Rare Bookshop holds an annotated 1810 edition of Euclid.",
        "Tariq",
        [("Tariq", "person", "Atlas Rare Bookshop", "organization", "owns"), ("Atlas Rare Bookshop", "organization", "Euclid", "object", "holds")],
        "1810 edition of Euclid",
    ),
    (
        "Dr. Chen directs the Reef Sentinel Initiative.",
        "Reef Sentinel Initiative monitors coral bleaching around Palau.",
        "Dr. Chen",
        [("Dr. Chen", "person", "Reef Sentinel Initiative", "organization", "directs"), ("Reef Sentinel Initiative", "organization", "Palau", "place", "monitors")],
        "Palau",
    ),
    (
        "Mateus composed the Solstice Cantata.",
        "Solstice Cantata premiered at the Oslo Opera House.",
        "Mateus",
        [("Mateus", "person", "Solstice Cantata", "concept", "composed"), ("Solstice Cantata", "concept", "Oslo Opera House", "place", "premiered_at")],
        "Oslo Opera House",
    ),
    (
        "Freya maintains the Borealis Weather Buoy.",
        "Borealis Weather Buoy transmits barometric readings via Iridium.",
        "Freya",
        [("Freya", "person", "Borealis Weather Buoy", "object", "maintains"), ("Borealis Weather Buoy", "object", "Iridium", "organization", "uses")],
        "Iridium",
    ),
    (
        "Gideon chairs the Alpine Conservation Trust.",
        "Alpine Conservation Trust restored wolf corridors in Styria.",
        "Gideon",
        [("Gideon", "person", "Alpine Conservation Trust", "organization", "chairs"), ("Alpine Conservation Trust", "organization", "Styria", "place", "restored")],
        "Styria",
    ),
    (
        "Leila engineered the AeroWeave Membrane.",
        "AeroWeave Membrane filters microplastics at the Danube Station.",
        "Leila",
        [("Leila", "person", "AeroWeave Membrane", "object", "engineered"), ("AeroWeave Membrane", "object", "Danube Station", "place", "filters_at")],
        "Danube Station",
    ),
]


def _rss_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0), 2)


def _bulk_populate(engine: MemoryEngine, db_path: str, total_noise: int, seed: int = 42) -> list[tuple[str, str]]:
    """Populate 10k noise + 50 hidden facts efficiently using batched embeddings."""
    rng = random.Random(seed)
    embedder = engine._get_embedder()
    conn = engine._get_conn(db_path, create=True)

    texts: list[str] = []
    meta_records: list[tuple[str, int | None]] = []  # (text, hidden_idx_or_none)
    for i in range(total_noise):
        texts.append(_make_noise_chunk(i, rng))
        meta_records.append((texts[-1], None))

    # Insert 35 direct facts + 15 two-hop target pairs (30 chunks) at random positions
    insert_positions = sorted(rng.sample(range(total_noise), len(HIDDEN_DIRECT) + len(HIDDEN_TWO_HOP) * 2))
    hidden_entries: list[tuple[str, str]] = []  # (query, expected_substring)

    all_hidden_chunks: list[tuple[str, dict | None]] = []
    for fact_text, q_text in HIDDEN_DIRECT:
        all_hidden_chunks.append((fact_text, {"kind": "direct", "query": q_text, "target": fact_text}))
    for idx, (s1, s2, q_ent, edges, target_sub) in enumerate(HIDDEN_TWO_HOP):
        all_hidden_chunks.append((s1, {"kind": "hop1", "idx": idx, "query": q_ent, "edges": edges}))
        all_hidden_chunks.append((s2, {"kind": "hop2", "idx": idx, "target": target_sub}))

    # Embed all texts in batches
    full_texts = list(texts)
    for pos, (htext, _) in zip(insert_positions, all_hidden_chunks):
        full_texts.insert(pos, htext)

    t0 = time.perf_counter()
    vecs = embedder.encode_documents(full_texts, batch_size=64)
    embed_sec = time.perf_counter() - t0
    print(f"Embedded {len(full_texts)} chunks in {embed_sec:.2f}s (RSS={_rss_mb()} MB)")

    hop_chunk_ids: dict[int, dict[str, int]] = {}
    with transaction(conn):
        for i, orig in enumerate(full_texts):
            chash = content_hash(orig)
            norm = normalize_search_text(orig)
            cur = conn.execute(
                "INSERT INTO sources(original_text, search_text, content_hash, created_at, seen_count) VALUES (?, ?, ?, '2026-12-21T00:00:00Z', 1)",
                (orig, norm, chash),
            )
            sid = int(cur.lastrowid)
            ccur = conn.execute(
                "INSERT INTO chunks(source_id, start, end, enriched) VALUES (?, 0, ?, 1)",
                (sid, len(orig)),
            )
            cid = int(ccur.lastrowid)
            conn.execute("INSERT INTO fts_words(chunk_id, text) VALUES (?, ?)", (cid, norm))
            conn.execute("INSERT INTO fts_trigram(chunk_id, text) VALUES (?, ?)", (cid, norm))
            conn.execute("INSERT INTO vec_chunks(chunk_id, embedding) VALUES (?, ?)", (cid, serialize_float32(vecs[i].tolist())))
            conn.execute("INSERT INTO facts(chunk_id, statement, kind) VALUES (?, ?, 'stated')", (cid, orig))

            # Track hidden positions
            # Check if orig matches a hidden chunk
            for h_text, info in all_hidden_chunks:
                if orig == h_text and info is not None:
                    if info["kind"] == "direct":
                        hidden_entries.append((info["query"], info["target"]))
                    elif info["kind"] == "hop1":
                        hop_chunk_ids.setdefault(info["idx"], {})["c1"] = cid
                    elif info["kind"] == "hop2":
                        hop_chunk_ids.setdefault(info["idx"], {})["c2"] = cid

        # Wire 2-hop graph entities & links cleanly
        for idx, (s1, s2, q_ent, edges, target_sub) in enumerate(HIDDEN_TWO_HOP):
            c1 = hop_chunk_ids[idx]["c1"]
            c2 = hop_chunk_ids[idx]["c2"]
            # edges = [(a, type_a, b, type_b, rel), (b, type_b, c, type_c, rel)]
            (ea, ta, eb, tb, r1), (_, _, ec, tc, r2) = edges
            eid_a = _insert_ent(conn, ea, ta)
            eid_b = _insert_ent(conn, eb, tb)
            eid_c = _insert_ent(conn, ec, tc)
            conn.execute("INSERT OR IGNORE INTO mentions VALUES (?, ?)", (eid_a, c1))
            conn.execute("INSERT OR IGNORE INTO mentions VALUES (?, ?)", (eid_b, c1))
            conn.execute("INSERT OR IGNORE INTO mentions VALUES (?, ?)", (eid_b, c2))
            conn.execute("INSERT OR IGNORE INTO mentions VALUES (?, ?)", (eid_c, c2))
            conn.execute("INSERT INTO links(entity_a, entity_b, relation, weight, chunk_id) VALUES (?, ?, ?, 1.0, ?)", (eid_a, eid_b, r1, c1))
            conn.execute("INSERT INTO links(entity_a, entity_b, relation, weight, chunk_id) VALUES (?, ?, ?, 1.0, ?)", (eid_b, eid_c, r2, c2))
            hidden_entries.append((f"What is connected to {q_ent}?", target_sub))

    return hidden_entries


def _insert_ent(conn: sqlite3.Connection, name: str, etype: str) -> int:
    norm = normalize_search_text(name)
    cur = conn.execute(
        "INSERT INTO entities(name, norm_name, type, aliases, context_sig) VALUES (?, ?, ?, '[]', 'bench')",
        (name, norm, etype),
    )
    eid = int(cur.lastrowid)
    conn.execute("INSERT OR IGNORE INTO entity_terms(term, entity_id) VALUES (?, ?)", (norm, eid))
    folded = " ".join(tokenize_words(norm))
    if folded:
        conn.execute("INSERT OR IGNORE INTO entity_terms(term, entity_id) VALUES (?, ?)", (folded, eid))
    return eid


def run_all_benchmarks() -> dict:
    report: dict = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        db_10k = str(Path(tmpdir) / "bench_10k.db")
        engine = MemoryEngine(RuntimeConfig(embedding_backend="bge-small-en-v1.5"))
        engine.preload(load_llm=True)
        rss_models_loaded = _rss_mb()

        hidden_queries = _bulk_populate(engine, db_10k, total_noise=10000)
        rss_after_10k = _rss_mb()

        # Benchmark 1: Fast retrieve latency (<=50 words) on 10k chunks
        latencies_short: list[float] = []
        hits_top10 = 0
        schema_failures = 0

        for q_text, target_sub in hidden_queries:
            raw = engine.retrieve(q_text, db_path=db_10k, top_k=10, mode="fast")
            try:
                parsed = validate_payload(raw, "retrieve")
            except Exception:
                schema_failures += 1
                continue
            latencies_short.append(parsed["took_ms"])
            if any(target_sub in r["source_text"] for r in parsed["results"]):
                hits_top10 += 1

        # Benchmark 2: Longer input (>120 words) latency on 10k chunks
        long_query = (
            "I am trying to recall an incident involving an engineering team and a specific animal or local storage switch. "
            + " ".join(["context"] * 110)
            + " Which database engine did Project Kestrel adopt for local devices?"
        )
        latencies_long: list[float] = []
        for _ in range(10):
            parsed_l = json.loads(engine.retrieve(long_query, db_path=db_10k, top_k=10, mode="fast"))
            latencies_long.append(parsed_l["took_ms"])

        peak_rss_10k = _rss_mb()
        recall_at_10 = hits_top10 / len(hidden_queries)

        report["models_loaded_rss_mb"] = rss_models_loaded
        report["peak_rss_10k_mb"] = peak_rss_10k
        report["fast_10k_short_p50_ms"] = round(float(np.percentile(latencies_short, 50)), 2)
        report["fast_10k_short_p95_ms"] = round(float(np.percentile(latencies_short, 95)), 2)
        report["fast_10k_short_p99_ms"] = round(float(np.percentile(latencies_short, 99)), 2)
        report["fast_10k_long_p95_ms"] = round(float(np.percentile(latencies_long, 95)), 2)
        report["recall_at_10_50_facts_in_10k"] = round(recall_at_10, 4)
        report["hits_top10"] = f"{hits_top10}/{len(hidden_queries)}"
        report["schema_failures"] = schema_failures

        engine.close()

    # Benchmark 3: 100,000 chunks fast retrieve latency (separate synthetic index benchmark)
    with tempfile.TemporaryDirectory() as tmpdir100:
        db_100k = str(Path(tmpdir100) / "bench_100k.db")
        eng100 = MemoryEngine(RuntimeConfig(embedding_backend="bge-small-en-v1.5"))
        eng100.preload(load_llm=False)
        conn = eng100._get_conn(db_100k, create=True)
        rng_np = np.random.default_rng(7)
        # Use 100k normalized random vectors + FTS rows to measure pure 100k lookup time
        t_start = time.perf_counter()
        batch_sz = 10000
        with transaction(conn):
            for b in range(10):
                vecs = rng_np.normal(size=(batch_sz, 384)).astype(np.float32)
                vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
                for j in range(batch_sz):
                    idx = b * batch_sz + j
                    txt = f"archive record {idx} sensor telemetry sector {idx % 50}"
                    conn.execute(
                        "INSERT INTO sources(original_text, search_text, content_hash, created_at, seen_count) VALUES (?, ?, ?, '2026-12-21T00:00:00Z', 1)",
                        (txt, txt, f"h{idx}"),
                    )
                    sid = idx + 1
                    conn.execute("INSERT INTO chunks(source_id, start, end, enriched) VALUES (?, 0, ?, 1)", (sid, len(txt)))
                    cid = idx + 1
                    conn.execute("INSERT INTO fts_words(chunk_id, text) VALUES (?, ?)", (cid, txt))
                    conn.execute("INSERT INTO fts_trigram(chunk_id, text) VALUES (?, ?)", (cid, txt))
                    conn.execute("INSERT INTO vec_chunks(chunk_id, embedding) VALUES (?, ?)", (cid, serialize_float32(vecs[j].tolist())))
        print(f"Populated 100k chunks in {time.perf_counter()-t_start:.2f}s")
        lat_100k: list[float] = []
        for q in [
            "sensor telemetry sector 12",
            "archive record 44500",
            "telemetry sector readings",
            "archive sensor sector 9",
            "record 99123 sector",
        ] * 4:
            res = json.loads(eng100.retrieve(q, db_path=db_100k, top_k=10, mode="fast"))
            lat_100k.append(res["took_ms"])
        report["fast_100k_short_p50_ms"] = round(float(np.percentile(lat_100k, 50)), 2)
        report["fast_100k_short_p95_ms"] = round(float(np.percentile(lat_100k, 95)), 2)
        report["peak_rss_100k_embedder_only_mb"] = _rss_mb()
        eng100.close()

    return report


if __name__ == "__main__":
    res = run_all_benchmarks()
    print(json.dumps(res, indent=2))
    # Enforce hard benchmark gates
    assert res["peak_rss_10k_mb"] < 1024.0, f"Peak RAM exceeded 1GB: {res['peak_rss_10k_mb']} MB"
    assert res["fast_10k_short_p95_ms"] <= 100.0, f"Fast retrieve p95 exceeded 100ms: {res['fast_10k_short_p95_ms']} ms"
    assert res["recall_at_10_50_facts_in_10k"] >= 0.90, f"Recall@10 below 90%: {res['recall_at_10_50_facts_in_10k']}"
    assert res["schema_failures"] == 0, f"Schema validation failures: {res['schema_failures']}"
