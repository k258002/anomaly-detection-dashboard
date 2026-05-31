from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, DoubleType
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.evaluation import MulticlassClassificationEvaluator, BinaryClassificationEvaluator
from pyspark.ml import Pipeline, PipelineModel
import os

# -- Configuration --------------------------------------------
KAFKA_BROKER        = "25.23.143.50:9092"
TOPIC               = "ecommerce-logs"
HDFS_TRAINING_DATA  = "hdfs://25.23.143.50:9000/user/ESHOP/ecommerce_logs_labeled.csv"
HDFS_MODEL_PATH     = "hdfs://25.23.143.50:9000/user/ESHOP/anomaly_detection/rf_model"
HDFS_OUTPUT         = "hdfs://25.23.143.50:9000/user/ESHOP/anomaly_detection/output_results"
HDFS_CHECKPOINT     = "hdfs://25.23.143.50:9000/user/ESHOP/anomaly_detection/checkpoint"
HDFS_CHECKPOINT_CON = "hdfs://25.23.143.50:9000/user/ESHOP/anomaly_detection/checkpoint_console"

# -- Initialize Spark Session ---------------------------------
spark = SparkSession.builder \
    .appName("AnomalyDetection_Kafka_RF") \
    .config("spark.sql.shuffle.partitions", "2") \
    .config("spark.default.parallelism", "2") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

print("=" * 60)
print("  ANOMALY DETECTION FRAMEWORK")
print("  Kafka + PySpark + Random Forest")
print("  Hadoop HDFS + YARN Cluster")
print("=" * 60)

# ============================================================
# PHASE 1 - CHECK IF A SAVED MODEL ALREADY EXISTS ON HDFS
# ============================================================
def model_exists():
    try:
        spark.read.parquet(HDFS_MODEL_PATH + "/metadata")
        return True
    except:
        return False

if model_exists():
    # Load the previously saved model and skip training
    print("\n[1] Saved model found -- loading from HDFS...")
    best_model = PipelineModel.load(HDFS_MODEL_PATH)
    print("    Model loaded successfully! Training skipped.")
else:
    print("\n[1] No saved model found -- starting training...")

    # -- PHASE 2 - LOAD TRAINING DATA FROM HDFS --------------
    print("\n[2] Loading training data from HDFS...")
    raw_df = spark.read.csv(
        HDFS_TRAINING_DATA, header=True, inferSchema=True
    )

    # Cast columns to correct types and fill nulls with 0
    training_df = raw_df \
        .withColumn("status_code",      F.col("status_code").cast(DoubleType())) \
        .withColumn("bytes_sent",       F.col("bytes_sent").cast(DoubleType())) \
        .withColumn("response_time_ms", F.col("response_time_ms").cast(DoubleType())) \
        .withColumn("is_anomaly",       F.col("is_anomaly").cast(IntegerType())) \
        .na.fill(0)

    total    = training_df.count()
    anomaly  = training_df.filter(F.col("is_anomaly") == 1).count()
    normal   = training_df.filter(F.col("is_anomaly") == 0).count()

    print(f"    Total  : {total:,}")
    print(f"    Anomaly: {anomaly:,} ({anomaly/total*100:.2f}%)")
    print(f"    Normal : {normal:,} ({normal/total*100:.2f}%)")

    # -- PHASE 3 - FIX CLASS IMBALANCE USING CLASS WEIGHTS ---
    # Formula: weight = total / (2 * class_count)
    # This gives the minority class (anomaly) a higher weight
    print("\n[3] Fixing class imbalance with class weights...")

    weight_normal  = total / (2.0 * normal)
    weight_anomaly = total / (2.0 * anomaly)

    print(f"    Normal weight  : {weight_normal:.4f}")
    print(f"    Anomaly weight : {weight_anomaly:.4f}")

    # Assign weight to each row based on its class label
    training_df = training_df.withColumn(
        "classWeight",
        F.when(F.col("is_anomaly") == 1, weight_anomaly)
         .otherwise(weight_normal)
    )

    # -- PHASE 4 - SPLIT DATA INTO TRAIN AND TEST SETS -------
    train_data, test_data = training_df.randomSplit([0.8, 0.2], seed=42)
    print(f"\n    Train: {train_data.count():,} | Test: {test_data.count():,}")

    # -- PHASE 5 - HYPERPARAMETER TUNING ---------------------
    # Try different combinations of numTrees and maxDepth
    # Pick the model with the best F1 score
    print("\n[4] Hyperparameter tuning...")

    assembler = VectorAssembler(
        inputCols=["status_code", "bytes_sent", "response_time_ms"],
        outputCol="features"
    )

    evaluator_f1 = MulticlassClassificationEvaluator(
        labelCol="is_anomaly", predictionCol="prediction", metricName="f1"
    )

    hyperparams = [
        {"numTrees": 50,  "maxDepth": 5},
        {"numTrees": 100, "maxDepth": 10},
        {"numTrees": 150, "maxDepth": 15},
    ]

    best_f1     = 0
    best_model  = None
    best_params = {}

    for params in hyperparams:
        rf = RandomForestClassifier(
            labelCol="is_anomaly",
            featuresCol="features",
            weightCol="classWeight",
            numTrees=params["numTrees"],
            maxDepth=params["maxDepth"],
            minInstancesPerNode=2,
            seed=42
        )
        pipeline = Pipeline(stages=[assembler, rf])
        model    = pipeline.fit(train_data)
        preds    = model.transform(test_data)
        f1       = evaluator_f1.evaluate(preds)
        print(f"    numTrees={params['numTrees']}, maxDepth={params['maxDepth']} -> F1={f1:.4f}")

        # Keep track of the best performing model
        if f1 > best_f1:
            best_f1     = f1
            best_model  = model
            best_params = params

    print(f"\n    Best: numTrees={best_params['numTrees']}, maxDepth={best_params['maxDepth']}")

    # -- PHASE 6 - EVALUATE BEST MODEL ON TEST DATA ----------
    print("\n[5] Final evaluation on test data...")
    test_preds = best_model.transform(test_data)

    acc_eval  = MulticlassClassificationEvaluator(labelCol="is_anomaly", predictionCol="prediction", metricName="accuracy")
    prec_eval = MulticlassClassificationEvaluator(labelCol="is_anomaly", predictionCol="prediction", metricName="weightedPrecision")
    rec_eval  = MulticlassClassificationEvaluator(labelCol="is_anomaly", predictionCol="prediction", metricName="weightedRecall")
    auc_eval  = BinaryClassificationEvaluator(labelCol="is_anomaly", rawPredictionCol="rawPrediction", metricName="areaUnderROC")

    accuracy  = acc_eval.evaluate(test_preds)
    precision = prec_eval.evaluate(test_preds)
    recall    = rec_eval.evaluate(test_preds)
    f1        = evaluator_f1.evaluate(test_preds)
    auc       = auc_eval.evaluate(test_preds)

    print("\n" + "=" * 50)
    print("  EVALUATION RESULTS")
    print("=" * 50)
    print(f"  Accuracy  : {accuracy:.4f}  ({accuracy*100:.2f}%)")
    print(f"  Precision : {precision:.4f}  ({precision*100:.2f}%)")
    print(f"  Recall    : {recall:.4f}  ({recall*100:.2f}%)")
    print(f"  F1 Score  : {f1:.4f}  ({f1*100:.2f}%)")
    print(f"  AUC-ROC   : {auc:.4f}  ({auc*100:.2f}%)")
    print("=" * 50)

    # Print confusion matrix grouped by actual vs predicted labels
    print("\n  Confusion Matrix:")
    test_preds.groupBy("is_anomaly", "prediction") \
        .count() \
        .orderBy("is_anomaly", "prediction") \
        .show()

    # -- PHASE 7 - SAVE MODEL TO HDFS ------------------------
    # Saving the model so training is skipped on next run
    print(f"\n[6] Saving model to HDFS...")
    best_model.write().overwrite().save(HDFS_MODEL_PATH)
    print(f"    Saved: {HDFS_MODEL_PATH}")
    print("    Training will be skipped on next run.")

# ============================================================
# PHASE 8 - KAFKA STREAMING
# ============================================================

# Define schema for incoming Kafka JSON messages
schema = StructType([
    StructField("timestamp",        StringType()),
    StructField("ip_address",       StringType()),
    StructField("user_id",          StringType()),
    StructField("session_id",       StringType()),
    StructField("method",           StringType()),
    StructField("uri",              StringType()),
    StructField("http_version",     StringType()),
    StructField("status_code",      StringType()),
    StructField("bytes_sent",       StringType()),
    StructField("referer",          StringType()),
    StructField("user_agent",       StringType()),
    StructField("response_time_ms", StringType()),
    StructField("anomaly_type",     StringType()),
    StructField("is_anomaly",       StringType()),
])

print("\n[7] Connecting to Kafka topic: " + TOPIC)

# Read raw stream from Kafka
raw_stream = spark.readStream \
    .format("kafka") \
    .option("kafka.bootstrap.servers", KAFKA_BROKER) \
    .option("subscribe", TOPIC) \
    .option("startingOffsets", "earliest") \
    .load()

# Parse JSON value from Kafka and cast columns to correct types
parsed_stream = raw_stream \
    .select(F.from_json(F.col("value").cast("string"), schema).alias("data")) \
    .select("data.*") \
    .withColumn("status_code",      F.col("status_code").cast(DoubleType())) \
    .withColumn("bytes_sent",       F.col("bytes_sent").cast(DoubleType())) \
    .withColumn("response_time_ms", F.col("response_time_ms").cast(DoubleType())) \
    .withColumn("is_anomaly",       F.col("is_anomaly").cast(IntegerType())) \
    .withColumn("classWeight",      F.lit(1.0)) \
    .na.fill(0)

# Apply the trained Random Forest model on the incoming stream
print("[8] Applying RF model on stream...")
rf_stream = best_model.transform(parsed_stream)

# Select only the relevant output columns
# Add a human-readable final_decision column (ANOMALY / NORMAL)
final_stream = rf_stream.select(
    "timestamp",
    "ip_address",
    "uri",
    "status_code",
    "response_time_ms",
    "bytes_sent",
    "anomaly_type",
    "is_anomaly",
    F.col("prediction").cast(IntegerType()).alias("rf_prediction"),
    F.when(F.col("prediction") == 1, "ANOMALY")
     .otherwise("NORMAL").alias("final_decision")
)

# Write anomalies to console every 10 seconds
console_query = final_stream \
    .filter(F.col("final_decision") == "ANOMALY") \
    .writeStream \
    .outputMode("append") \
    .format("console") \
    .option("truncate", False) \
    .option("numRows", 20) \
    .option("checkpointLocation", HDFS_CHECKPOINT_CON) \
    .trigger(processingTime="10 seconds") \
    .start()

# Write all results (normal + anomaly) to HDFS as CSV
hdfs_query = final_stream \
    .writeStream \
    .outputMode("append") \
    .format("csv") \
    .option("path", HDFS_OUTPUT) \
    .option("checkpointLocation", HDFS_CHECKPOINT) \
    .option("header", True) \
    .trigger(processingTime="10 seconds") \
    .start()

print("\n" + "=" * 60)
print("  STREAMING STARTED!")
print("  Only RF active -- Class Imbalance Fixed!")
print("  Anomalies will appear every 10 seconds...")
print("  Press Ctrl+C to stop")
print("=" * 60)

# Keep the streaming query alive until manually stopped
console_query.awaitTermination()