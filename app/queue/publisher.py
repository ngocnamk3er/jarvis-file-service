"""Publishes messages for the ingestion pipeline.

Callers do not publish directly any more: a message that matters is written to
the `outbox` table in the same transaction as the change that needs it, and
app/saga/outbox.py's relay calls publish_messages() with whatever is unsent.
See that module for why.

A new connection per call, not a shared one — called via asyncio.to_thread()
from async code, which runs this in a thread-pool thread, and pika's
BlockingConnection isn't safe to share across threads. One call publishes a
whole batch over one connection.
"""

import json

import pika

from app.core.config import settings
from app.queue import topology


def publish_messages(messages: list[tuple[str, dict]]) -> None:
    """Publish (queue, payload) pairs, returning only once the broker has
    confirmed every one of them.

    Publisher confirms are the point: without them `basic_publish` returns as
    soon as the bytes are handed to the socket, so a message the broker
    refused or never routed would be reported as sent, and the outbox would
    mark it done. With confirms a refusal raises here, and the row stays
    unsent for the next attempt.
    """
    if not messages:
        return
    credentials = pika.PlainCredentials(settings.RABBITMQ_USER, settings.RABBITMQ_PASSWORD)
    connection = pika.BlockingConnection(
        pika.ConnectionParameters(
            host=settings.RABBITMQ_HOST, port=settings.RABBITMQ_AMQP_PORT, credentials=credentials,
        )
    )
    try:
        channel = connection.channel()
        topology.declare_topology(channel)
        channel.confirm_delivery()
        for queue, payload in messages:
            channel.basic_publish(
                exchange="",
                routing_key=queue,
                body=json.dumps(payload),
                properties=pika.BasicProperties(delivery_mode=2, content_type="application/json"),
                mandatory=True,
            )
    finally:
        connection.close()
