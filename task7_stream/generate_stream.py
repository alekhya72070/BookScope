import json
import time
import random
import os
from datetime import datetime

OUTPUT_DIR = "task7_stream/incoming"

os.makedirs(OUTPUT_DIR, exist_ok=True)

books = [
    {"book_id": 101, "category": "Fiction"},
    {"book_id": 102, "category": "Science"},
    {"book_id": 103, "category": "Technology"},
    {"book_id": 104, "category": "History"},
    {"book_id": 105, "category": "Business"}
]

stock = {
    101: 25,
    102: 18,
    103: 12,
    104: 30,
    105: 15
}

event_id = 1

print("Bookstore inventory event generator started...")
print("Generating a new event every 3 seconds.")
print("Press CTRL + C to stop.")

try:
    while True:
        book = random.choice(books)
        book_id = book["book_id"]

        copies_sold = random.randint(1, 4)
        stock[book_id] = max(0, stock[book_id] - copies_sold)

        event = {
            "event_id": event_id,
            "book_id": book_id,
            "category": book["category"],
            "copies_sold": copies_sold,
            "current_stock": stock[book_id],
            "event_time": datetime.now().isoformat()
        }

        filename = f"event_{event_id}.json"
        filepath = os.path.join(OUTPUT_DIR, filename)

        with open(filepath, "w") as file:
            json.dump(event, file)

        print("New event:", event)

        event_id += 1
        time.sleep(3)

except KeyboardInterrupt:
    print("\nEvent generator stopped.")