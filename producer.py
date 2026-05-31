import csv
import json
import time
from kafka import KafkaProducer

# ── Config ────────────────────────────────────────────────────────────────────
KAFKA_BROKER = "25.23.143.50:9092"
TOPIC        = "ecommerce-logs"
CSV_FILE     = "C:/hadoop/hadoop/ecommerce_logs_labeled.csv"
# ─────────────────────────────────────────────────────────────────────────────

producer = KafkaProducer(
    bootstrap_servers=KAFKA_BROKER,
    value_serializer=lambda v: json.dumps(v).encode('utf-8')
)

print("=" * 50)
print("  KAFKA PRODUCER STARTED")
print(f"  Topic: {TOPIC}")
print(f"  Broker: {KAFKA_BROKER}")
print("=" * 50)

count = 0
with open(CSV_FILE, encoding='utf-8', errors='ignore') as f:
    reader = csv.DictReader(f)
    for row in reader:
        producer.send(TOPIC, value=dict(row))
        count += 1
        if count % 1000 == 0:
            print(f"  Sent {count:,} records...")
        time.sleep(0.001)  # Thoda slow karo taake stream feel aaye

producer.flush()
print(f"\n  Total records sent: {count:,}")
print("  Producer Done! ✅")
