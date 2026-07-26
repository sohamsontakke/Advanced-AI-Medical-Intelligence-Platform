import sqlite3
import json

# Connect to database
conn = sqlite3.connect('knee_oa.db')
cursor = conn.cursor()

# Show all tables
print("=" * 60)
print("TABLES IN DATABASE")
print("=" * 60)
cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
tables = cursor.fetchall()
for table in tables:
    print(f"- {table[0]}")

print("\n" + "=" * 60)
print("PREDICTION_HISTORY TABLE - ALL RECORDS")
print("=" * 60)

# Get all predictions
cursor.execute("""
    SELECT id, original_filename, predicted_class_name, confidence, 
           created_at, llm_report 
    FROM prediction_history 
    ORDER BY id DESC
""")

records = cursor.fetchall()
print(f"\nTotal records: {len(records)}\n")

for row in records:
    print(f"ID: {row[0]}")
    print(f"  Filename: {row[1]}")
    print(f"  Prediction: {row[2]}")
    print(f"  Confidence: {row[3]:.2%}")
    print(f"  Created: {row[4]}")
    print(f"  LLM Report: {row[5][:100] if row[5] else 'None'}...")
    print("-" * 60)

# Get confidence scores for latest prediction
cursor.execute("SELECT id, confidence_scores FROM prediction_history ORDER BY id DESC LIMIT 1")
latest = cursor.fetchone()
if latest:
    print(f"\nLATEST PREDICTION (ID {latest[0]}) - CONFIDENCE SCORES:")
    scores = json.loads(latest[1])
    for grade, score in scores.items():
        print(f"  {grade}: {score:.2%}")

conn.close()
print("\n" + "=" * 60)
