from pyspark.sql import SparkSession
from pyspark.sql.types import (
    StructType, StructField,
    IntegerType, StringType
)
from pyspark.sql.functions import col, when

# 1. Create Spark Session
spark = (
    SparkSession.builder
    .appName("BookstoreRealTimeMonitoring")
    .master("local[*]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

print("BOOKSTORE REAL-TIME INVENTORY MONITORING")
print("Spark Structured Streaming Started")

# 2. Define incoming event schema
schema = StructType([
    StructField("event_id", IntegerType(), True),
    StructField("book_id", IntegerType(), True),
    StructField("category", StringType(), True),
    StructField("copies_sold", IntegerType(), True),
    StructField("current_stock", IntegerType(), True),
    StructField("event_time", StringType(), True)
])

# 3. Read continuously arriving JSON files
stream_df = (
    spark.readStream
    .schema(schema)
    .json("task7_stream/incoming")
)

# 4. Transform and filter streaming data
processed_df = stream_df.withColumn(
    "stock_status",
    when(col("current_stock") <= 5, "LOW STOCK")
    .otherwise("AVAILABLE")
)

# 5. Display real-time results
query = (
    processed_df.writeStream
    .format("console")
    .outputMode("append")
    .option("truncate", "false")
    .trigger(processingTime="5 seconds")
    .start()
)

query.awaitTermination()