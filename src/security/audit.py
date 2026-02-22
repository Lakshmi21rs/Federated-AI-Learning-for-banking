"""
Audit Logging Module
====================

Provides secure and tamper-evident logging of critical events
for the Secure Federated Learning System.
"""

import hashlib
import json
import os
import time
from loguru import logger


class AuditLogger:
    """
    Provides an append-only audit log for security-relevant events.
    Each log entry is cryptographically hashed and chained.
    """

    def __init__(self, log_dir: str = "logs", filename: str = "audit_log.json"):
        self.log_dir = log_dir
        self.log_file = os.path.join(log_dir, filename)
        self.last_hash = None
        os.makedirs(self.log_dir, exist_ok=True)

        if os.path.exists(self.log_file):
            with open(self.log_file, "r", encoding="utf-8") as f:
                logs = json.load(f)
                if logs:
                    self.last_hash = logs[-1].get("hash")
        else:
            with open(self.log_file, "w", encoding="utf-8") as f:
                json.dump([], f, indent=4)

        logger.info(f"AuditLogger initialized → {self.log_file}")

    def _compute_hash(self, record: dict) -> str:
        """
        Compute SHA-256 hash for the log entry (with previous hash).
        """
        record_str = json.dumps(record, sort_keys=True).encode("utf-8")
        return hashlib.sha256(record_str).hexdigest()

    def log_event(self, event_type: str, details: dict):
        """
        Log a security-relevant event with cryptographic integrity.
        :param event_type: Short string like 'MODEL_UPDATE', 'SECURITY_ALERT'
        :param details: Dictionary of event data.
        """
        record = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
            "event_type": event_type,
            "details": details,
            "previous_hash": self.last_hash,
        }

        record["hash"] = self._compute_hash(record)
        self.last_hash = record["hash"]

        # Append to audit log
        try:
            with open(self.log_file, "r+", encoding="utf-8") as f:
                logs = json.load(f)
                logs.append(record)
                f.seek(0)
                json.dump(logs, f, indent=4)
            logger.info(f"Audit event logged: {event_type}")
        except Exception as e:
            logger.error(f"Failed to write audit log: {e}")

    def verify_integrity(self) -> bool:
        """
        Verify integrity of the audit log chain.
        :return: True if log is valid, False if tampering detected.
        """
        try:
            with open(self.log_file, "r", encoding="utf-8") as f:
                logs = json.load(f)
            prev_hash = None
            for record in logs:
                expected_hash = self._compute_hash(
                    {k: v for k, v in record.items() if k != "hash"}
                )
                if expected_hash != record["hash"]:
                    logger.error(f"Tampering detected in record: {record}")
                    return False
                if record["previous_hash"] != prev_hash:
                    logger.error("Hash chain broken — possible tampering.")
                    return False
                prev_hash = record["hash"]
            logger.info("Audit log integrity verified successfully.")
            return True
        except Exception as e:
            logger.error(f"Audit verification failed: {e}")
            return False


# Optional test
if __name__ == "__main__":
    audit = AuditLogger()
    audit.log_event("TEST_EVENT", {"client_id": "123", "message": "Hello World"})
    print("Integrity check:", audit.verify_integrity())
