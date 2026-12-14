"""Configure Chinese retrieval per trusted memory collection in Moyuan 2.4.7."""
from moyuan_chinese import ChineseMemoryFactory as _TimelineFactory
from moyuan_kag_learned import KagLearnedFactory

class ChineseMemoryFactory:
    @classmethod
    def from_config(cls, config, *, memory_profile="general"):
        """General and group memory use the host experts. Dated journals opt into the tested preset."""
        if memory_profile in ("general", "group_chat"):
            return KagLearnedFactory.from_config(config)
        if memory_profile == "personal_timeline":
            factory = _TimelineFactory.from_config(config)
            factory.chinese_preset = "hybrid"
            return factory
        raise ValueError("memory_profile must be general, group_chat, or personal_timeline")

