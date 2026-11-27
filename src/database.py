import os
from datetime import datetime
from dotenv import load_dotenv
import mysql.connector

# Load credentials from local .env file
load_dotenv()

DB_CONFIG = {
    "host": os.getenv("MYSQL_HOST", "localhost"),
    "port": int(os.getenv("MYSQL_PORT", "3306")),
    "user": os.getenv("MYSQL_USER", "root"),
    "password": os.environ["MYSQL_PASSWORD"],  # Required in .env (no hardcoded fallback)
    "database": os.getenv("MYSQL_DB", "omnifake_db"),
}


def get_connection(include_db: bool = True):
    cfg = DB_CONFIG.copy()
    if not include_db:
        cfg.pop("database")
    return mysql.connector.connect(**cfg)


def init_database():
    """Creates the database and required tables if they do not exist."""
    conn = get_connection(include_db=False)
    cursor = conn.cursor()
    cursor.execute(f"CREATE DATABASE IF NOT EXISTS `{DB_CONFIG['database']}` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;")
    conn.commit()
    cursor.close()
    conn.close()

    conn = get_connection(include_db=True)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            user_id INT AUTO_INCREMENT PRIMARY KEY,
            username VARCHAR(100) UNIQUE NOT NULL,
            email VARCHAR(150) UNIQUE NOT NULL,
            password_hash VARCHAR(255) NOT NULL,
            role ENUM('analyst', 'admin') DEFAULT 'analyst',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        ) ENGINE=InnoDB;
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS scan_history (
            scan_id INT AUTO_INCREMENT PRIMARY KEY,
            file_name VARCHAR(255) NOT NULL,
            media_type ENUM('image', 'audio', 'video_silent', 'video_audiovisual') NOT NULL,
            verdict ENUM('AUTHENTIC / REAL', 'DEEPFAKE / SYNTHETIC', 'UNCERTAIN') NOT NULL,
            fused_fake_prob FLOAT NOT NULL,
            confidence_pct FLOAT NOT NULL,
            visual_fake_prob FLOAT NULL,
            audio_fake_prob FLOAT NULL,
            uncertainty_reason TEXT NULL,
            visual_summary TEXT NULL,
            audio_summary TEXT NULL,
            inference_time_ms FLOAT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        ) ENGINE=InnoDB;
    """)

    conn.commit()
    cursor.close()
    conn.close()
    print(f"[DB] MySQL database '{DB_CONFIG['database']}' initialized successfully.")


def log_scan_result(record: dict) -> int:
    """Inserts a completed scan analysis into MySQL and returns the new scan_id."""
    conn = get_connection(include_db=True)
    cursor = conn.cursor()

    query = """
        INSERT INTO scan_history (
            file_name, media_type, verdict, fused_fake_prob, confidence_pct,
            visual_fake_prob, audio_fake_prob, uncertainty_reason,
            visual_summary, audio_summary, inference_time_ms
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    """
    values = (
        record["file_name"],
        record["media_type"],
        record["verdict"],
        record["fused_fake_prob"],
        record["confidence_pct"],
        record.get("visual_fake_prob"),
        record.get("audio_fake_prob"),
        record.get("uncertainty_reason"),
        record.get("visual_summary"),
        record.get("audio_summary"),
        record["inference_time_ms"],
    )
    cursor.execute(query, values)
    conn.commit()
    scan_id = cursor.lastrowid
    cursor.close()
    conn.close()
    return scan_id


def get_recent_scans(limit: int = 50) -> list[dict]:
    """Fetches recent scan history records for the frontend dashboard."""
    conn = get_connection(include_db=True)
    cursor = conn.cursor(dictionary=True)
    cursor.execute(
        "SELECT * FROM scan_history ORDER BY created_at DESC LIMIT %s",
        (limit,),
    )
    rows = cursor.fetchall()
    for r in rows:
        if isinstance(r.get("created_at"), datetime):
            r["created_at"] = r["created_at"].strftime("%Y-%m-%d %H:%M:%S")
    cursor.close()
    conn.close()
    return rows


def get_dashboard_stats() -> dict:
    """Returns aggregate counts for the dashboard KPI cards."""
    conn = get_connection(include_db=True)
    cursor = conn.cursor(dictionary=True)
    cursor.execute("""
        SELECT
            COUNT(*) AS total_scans,
            SUM(CASE WHEN verdict = 'DEEPFAKE / SYNTHETIC' THEN 1 ELSE 0 END) AS deepfake_count,
            SUM(CASE WHEN verdict = 'AUTHENTIC / REAL' THEN 1 ELSE 0 END) AS real_count,
            SUM(CASE WHEN verdict = 'UNCERTAIN' THEN 1 ELSE 0 END) AS uncertain_count,
            ROUND(AVG(inference_time_ms), 1) AS avg_latency_ms
        FROM scan_history;
    """)
    stats = cursor.fetchone()
    cursor.close()
    conn.close()
    return {
        "total_scans": int(stats["total_scans"] or 0),
        "deepfake_count": int(stats["deepfake_count"] or 0),
        "real_count": int(stats["real_count"] or 0),
        "uncertain_count": int(stats["uncertain_count"] or 0),
        "avg_latency_ms": float(stats["avg_latency_ms"] or 0.0),
    }


if __name__ == "__main__":
    init_database()