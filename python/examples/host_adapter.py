"""A generic host boundary. Replace queue/transport with your existing application.

Call received() AFTER authenticating the platform sender but BEFORE deciding
whether to reply. This handles incoming messages which never start a Hermes turn.
No model tool can provide scope, author, delivery confirmation, or source IDs.
"""
import time
from moyuan import MemoryService, HumanMessage


class HostMemory:
    def __init__(self, db_path):
        self.memory = MemoryService(db_path)
        self.memory.start()

    def received(self, *, platform_event_id, stable_channel_id, verified_author_id, original_text, is_bot=False):
        if is_bot:
            return {'status': 'ignored-bot'}
        return self.memory.ingest(HumanMessage(platform_event_id, stable_channel_id,
                                              verified_author_id, original_text, time.time()))

    def before_generation(self, *, stable_channel_id, verified_author_id, query):
        return self.memory.context(stable_channel_id, verified_author_id, query)

    def confirmed_transport(self, *, stable_channel_id, verified_author_id, context, platform_receipt_id):
        return self.memory.delivered(stable_channel_id, verified_author_id, context.receipt, platform_receipt_id)

    def shutdown(self):
        return self.memory.shutdown()
