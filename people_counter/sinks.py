"""Destinations for crossing events: MySQL for history, MQTT for live dashboards."""

import os
from datetime import datetime


class MySQLSink:
    def __init__(self, host, user, password, database):
        import mysql.connector

        self._db = mysql.connector.connect(
            host=host, user=user, password=password, database=database
        )
        self._cursor = self._db.cursor()

    def send(self, direction: str, count: int, timestamp: datetime) -> None:
        self._cursor.execute(
            "INSERT INTO people_log (direction, count, timestamp) VALUES (%s, %s, %s)",
            (direction, count, timestamp),
        )
        self._db.commit()

    def close(self) -> None:
        self._cursor.close()
        self._db.close()


class MQTTSink:
    """Publish running totals to people/in and people/out (read by Node-RED)."""

    def __init__(self, host, port):
        import paho.mqtt.client as mqtt

        self._client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        self._client.connect(host, port, keepalive=60)
        self._client.loop_start()

    def send(self, direction: str, count: int, timestamp: datetime) -> None:
        self._client.publish(f"people/{direction.lower()}", str(count))

    def close(self) -> None:
        self._client.loop_stop()
        self._client.disconnect()


def sinks_from_env() -> list:
    """Create only the sinks whose host is set in the environment."""
    sinks = []
    if os.getenv("MYSQL_HOST"):
        sinks.append(
            MySQLSink(
                host=os.environ["MYSQL_HOST"],
                user=os.environ["MYSQL_USER"],
                password=os.environ["MYSQL_PASSWORD"],
                database=os.getenv("MYSQL_DATABASE", "people_counter"),
            )
        )
    if os.getenv("MQTT_HOST"):
        sinks.append(MQTTSink(os.environ["MQTT_HOST"], int(os.getenv("MQTT_PORT", "1883"))))
    return sinks
