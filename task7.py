
import time
import random
from datetime import datetime

from pyspark.sql import SparkSession
from pyspark.sql.types import (
    StructType, StructField,
    IntegerType, StringType
)
from pyspark.sql.functions import col, when

# Start Spark
spark = (
    SparkSession.builder
    .appName("Bookstore_RealTime_Monitoring")
    .master("local[*]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

print("\nBOOKSTORE REAL-TIME INVENTORY MONITORING")
print("PySpark Micro-Batch Processing Started\n")

# Event schema
schema = StructType([
    StructField("event_id", IntegerType(), True),
    StructField("book_id", IntegerType(), True),
    StructField("category", StringType(), True),
    StructField("copies_sold", IntegerType(), True),
    StructField("current_stock", IntegerType(), True),
    StructField("event_time", StringType(), True)
])

books = [
    (101, "Fiction"),
    (102, "Science"),
    (103, "Technology"),
    (104, "History"),
    (105, "Business")
]

stock = {
    101: 25,
    102: 20,
    103: 18,
    104: 30,
    105: 22
}

event_id = 1
total_events = 0

# Simulate continuously arriving batches
for batch_number in range(1, 11):

    events = []

    for i in range(5):
        book_id, category = random.choice(books)

        copies_sold = random.randint(1, 4)

        if stock[book_id] <= 0:
            stock[book_id] = 25

        stock[book_id] -= copies_sold

        event = (
            event_id,
            book_id,
            category,
            copies_sold,
            stock[book_id],
            datetime.now().isoformat()
        )

        events.append(event)
        event_id += 1

    start_time = time.perf_counter()

    # Ingest the new batch into Spark
    df = spark.createDataFrame(events, schema)

    # Process and identify low stock
    result = df.withColumn(
        "stock_status",
        when(col("current_stock") <= 5, "LOW STOCK")
        .otherwise("AVAILABLE")
    )

    print(f"\n========== BATCH {batch_number} ==========")

    result.show(truncate=False)

    processing_time = time.perf_counter() - start_time

    total_events += len(events)

    throughput = len(events) / max(processing_time, 0.000001)

    print("Events processed:", len(events))
    print("Processing latency:", round(processing_time, 4), "seconds")
    print("Throughput:", round(throughput, 2), "events/second")

    time.sleep(2)

print("\nREAL-TIME PROCESSING COMPLETED")
print("Total events processed:", total_events)

spark.stop()
