# Import Libraries
import json
import psycopg2
import pandas as pd
from psycopg2 import pool, OperationalError

# Import Custom Modules
from app.config.settings import DATABASE_URL

connection_pool = None
def init_pool():
    global connection_pool
    connection_pool = pool.SimpleConnectionPool(1, 10, DATABASE_URL)

def get_connection():
    return psycopg2.connect(DATABASE_URL)

def execute_query(query, params = None):
    def run(conn):
        cursor = conn.cursor()
        cursor.execute(query, params or ())
        try:
            result = cursor.fetchall()
        except:
            result = None
        conn.commit()
        cursor.close()
        return result

    conn = connection_pool.getconn()
    try:
        return run(conn)
    except OperationalError:
        connection_pool.putconn(conn, close = True)
        conn = connection_pool.getconn()
        return run(conn)
    finally:
        try:
            connection_pool.putconn(conn)
        except:
            pass

def init_db():
    conn = get_connection()
    cursor = conn.cursor()
    # Create prediction table if it doesn't exists!!
    cursor.execute(
        """
            CREATE TABLE IF NOT EXISTS predictions (
                ID SERIAL PRIMARY KEY,
                PREDICTION_ID VARCHAR(255),
                CUSTOMER_ID VARCHAR(255),
                MODEL_ROLE VARCHAR(20),
                MODEL_RUN_ID VARCHAR(500),
                CHURN_PREDICTION VARCHAR(10),
                CHURN_PROBABILITY FLOAT,
                LGB_PREDICTION FLOAT,
                XGB_PREDICTION FLOAT,
                CAT_PREDICTION FLOAT,
                LGB_INFER_TIME FLOAT,
                XGB_INFER_TIME FLOAT,
                CAT_INFER_TIME FLOAT,
                ENSEMBLE_INFER_TIME FLOAT,
                END_TO_END_LATENCY FLOAT,
                TIMESTAMP TIMESTAMP DEFAULT NOW()
            );
        """
    )
    # Create raw_input table if it doesn't exists!!
    cursor.execute(
        """
            CREATE TABLE IF NOT EXISTS raw_inputs (
                ID SERIAL PRIMARY KEY,
                PREDICTION_ID VARCHAR(255),
                CUSTOMER_ID VARCHAR(255),
                GENDER VARCHAR(10),
                SENIOR_CITIZEN INTEGER,
                PARTNER VARCHAR(5),
                DEPENDENTS VARCHAR(5),
                TENURE INTEGER,
                PHONE_SERVICE VARCHAR(5),
                MULTIPLE_LINES VARCHAR(20),
                INTERNET_SERVICE VARCHAR(20),
                ONLINE_SECURITY VARCHAR(20),
                ONLINE_BACKUP VARCHAR(20),
                DEVICE_PROTECTION VARCHAR(20),
                TECH_SUPPORT VARCHAR(20),
                STREAMING_TV VARCHAR(20),
                STREAMING_MOVIES VARCHAR(20),
                CONTRACT VARCHAR(20),
                PAPERLESS_BILLING VARCHAR(5),
                PAYMENT_METHOD VARCHAR(40),
                MONTHLY_CHARGES FLOAT,
                TOTAL_CHARGES FLOAT,
                TIMESTAMP TIMESTAMP DEFAULT NOW()
            );
        """
    )
    # Safe migration for databases created before feedback monitoring existed.
    cursor.execute(
        """
            ALTER TABLE predictions
            ADD COLUMN IF NOT EXISTS ACTUAL_LABEL INT,
            ADD COLUMN IF NOT EXISTS LABEL_RECEIVED_AT TIMESTAMP;
        """
    )
    # Create model_version table if it doesn't exists!!
    cursor.execute(
        """
            CREATE TABLE IF NOT EXISTS model_versions (
                RUN_ID VARCHAR(500) PRIMARY KEY,
                ROLE VARCHAR(20),
                TRAINED_AT TIMESTAMP,
                PROMOTED_AT TIMESTAMP DEFAULT NOW(),
                RETIRED_AT TIMESTAMP,
                IS_ACTIVE INT,
                MODEL_WEIGHTS JSONB,
                ROC_AUC_SCORES JSONB,
                LGB_PARAMETERS JSONB,
                XGB_PARAMETERS JSONB,
                CAT_PARAMETERS JSONB,
                NUM_API_REQ_SERVED INT,
                AVG_LGB_INFER_TIME FLOAT,
                AVG_XGB_INFER_TIME FLOAT,
                AVG_CAT_INFER_TIME FLOAT,
                AVG_ENSEMBLE_INFER_TIME FLOAT,
                AVG_END_TO_END_LATENCY FLOAT
            );
        """
    )
    # Store every monitoring decision so retraining decisions are auditable.
    cursor.execute(
        """
            CREATE TABLE IF NOT EXISTS monitoring_runs (
                ID SERIAL PRIMARY KEY,
                CHECKED_AT TIMESTAMP DEFAULT NOW(),
                SAMPLE_COUNT INT,
                DRIFT_SHARE FLOAT,
                PSI FLOAT,
                RECALL FLOAT,
                F1_SCORE FLOAT,
                ROC_AUC FLOAT,
                RETRAIN_REQUIRED BOOLEAN NOT NULL,
                REASONS JSONB NOT NULL DEFAULT '[]'::jsonb
            );
        """
    )
    # A monitoring decision creates one request. A worker/Airflow can update its
    # status while the API exposes the lifecycle to the dashboard.
    cursor.execute(
        """
            CREATE TABLE IF NOT EXISTS retraining_jobs (
                JOB_ID VARCHAR(255) PRIMARY KEY,
                MONITORING_RUN_ID INT REFERENCES monitoring_runs(ID),
                STATUS VARCHAR(30) NOT NULL,
                REASONS JSONB NOT NULL DEFAULT '[]'::jsonb,
                CREATED_AT TIMESTAMP DEFAULT NOW(),
                STARTED_AT TIMESTAMP,
                COMPLETED_AT TIMESTAMP,
                TRAINING_RUN_ID VARCHAR(500),
                ERROR_MESSAGE TEXT
            );
        """
    )

    conn.commit()
    cursor.close()
    conn.close()
