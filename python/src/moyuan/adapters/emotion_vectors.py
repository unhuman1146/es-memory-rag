"""Optional emotion-model contract. No model weights, network client or writes.

The host computes features outside ChatPath. This bridge only compares existing
features after relevance/ACL gates; an absent or unusable feature is UNKNOWN.
Emotion vectors are a different space from semantic retrieval embeddings.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Protocol, Sequence


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _number(value, low, high):
    return type(value) in (int, float) and math.isfinite(value) and low <= value <= high


@dataclass(frozen=True)
class EmotionModelIdentity:
    provider: str
    model: str
    revision: str
    dimension: int
    feature_schema: str

    def __post_init__(self):
        if not all(_text(x) for x in (self.provider, self.model, self.revision, self.feature_schema)):
            raise ValueError('emotion identity requires provider/model/revision/feature_schema')
        if type(self.dimension) is not int or not 0 < self.dimension <= 65536:
            raise ValueError('invalid emotion vector dimension')


@dataclass(frozen=True)
class EmotionTurn:
    message_id: str
    speaker_id: str
    role: str
    text: str

    def __post_init__(self):
        if self.role not in ('user', 'assistant') or not all(
                _text(x) for x in (self.message_id, self.speaker_id, self.text)):
            raise ValueError('emotion context requires attributed raw turns')


@dataclass(frozen=True)
class EmotionInput:
    turns: tuple[EmotionTurn, ...]
    target_message_id: str

    def __post_init__(self):
        object.__setattr__(self, 'turns', tuple(self.turns))
        if not all(isinstance(t, EmotionTurn) for t in self.turns):
            raise ValueError('invalid emotion context')
        ids = [t.message_id for t in self.turns]
        targets = [t for t in self.turns if t.message_id == self.target_message_id]
        if len(set(ids)) != len(ids) or len(targets) != 1 or targets[0].role != 'user':
            raise ValueError('emotion target must identify one raw human turn')


@dataclass(frozen=True)
class EmotionFeatures:
    identity: EmotionModelIdentity
    speaker_id: str
    evidence_ids: tuple[str, ...]
    vector: tuple[float, ...] | None = None
    confidence: float | None = None
    valence: float | None = None
    arousal: float | None = None
    # Optional named classifier outputs: None means unknown, not negative.
    axes: tuple[tuple[str, float | None], ...] = ()

    def __post_init__(self):
        if not isinstance(self.identity, EmotionModelIdentity) or not _text(self.speaker_id):
            raise ValueError('emotion features require model and speaker identity')
        if isinstance(self.evidence_ids, str):
            raise ValueError('emotion evidence must be a sequence of message ids')
        object.__setattr__(self, 'evidence_ids', tuple(self.evidence_ids))
        if not self.evidence_ids or not all(_text(x) for x in self.evidence_ids):
            raise ValueError('emotion features require source evidence ids')
        for name, value, low in (('confidence', self.confidence, 0),
                                 ('valence', self.valence, -1), ('arousal', self.arousal, 0)):
            if value is not None and not _number(value, low, 1):
                raise ValueError('invalid emotion ' + name)
        object.__setattr__(self, 'axes', tuple(tuple(item) for item in self.axes))
        names = set()
        for name, value in self.axes:
            if not _text(name) or name in names or (value is not None and not _number(value, 0, 1)):
                raise ValueError('invalid emotion axis')
            names.add(name)
        if self.vector is not None:
            object.__setattr__(self, 'vector', tuple(self.vector))
            if len(self.vector) != self.identity.dimension or any(
                    type(x) not in (int, float) or not math.isfinite(x) for x in self.vector):
                raise ValueError('emotion vector must match dimension and contain finite numbers')
            norm = math.hypot(*self.vector)
            if not math.isfinite(norm) or norm == 0:
                raise ValueError('emotion vector must have a finite nonzero norm; use None for unknown')


class EmotionEncoder(Protocol):
    """Future local/API adapters implement this; outputs preserve batch order.

    The host verifies evidence attribution against each input before caching.
    No emotion output automatically overwrites the historical L1 snapshot.
    """
    def identity(self) -> EmotionModelIdentity: ...

    def encode(self, inputs: Sequence[EmotionInput]) -> Sequence[EmotionFeatures | None]: ...


def encode_checked(encoder: EmotionEncoder, inputs: Sequence[EmotionInput]):
    """Worker-side validation for a future encoder. Never called by ChatPath.

    Errors remain explicit to the worker. A missing prediction is None; it must
    not be persisted as a neutral observation or an all-zero feature vector.
    """
    inputs = tuple(inputs)
    if not all(isinstance(item, EmotionInput) for item in inputs):
        raise ValueError('invalid emotion model inputs')
    identity = encoder.identity()
    if not isinstance(identity, EmotionModelIdentity):
        raise ValueError('invalid emotion model identity')
    outputs = tuple(encoder.encode(inputs))
    if encoder.identity() != identity or len(outputs) != len(inputs):
        raise ValueError('emotion model changed or output batch length mismatched')
    for request, feature in zip(inputs, outputs):
        if feature is None:
            continue
        target = next(t for t in request.turns if t.message_id == request.target_message_id)
        evidence = {t.message_id for t in request.turns if t.role == 'user' and t.speaker_id == target.speaker_id}
        if (not isinstance(feature, EmotionFeatures) or feature.identity != identity
                or feature.speaker_id != target.speaker_id
                or target.message_id not in feature.evidence_ids
                or not set(feature.evidence_ids).issubset(evidence)):
            raise ValueError('emotion output has incompatible model or source attribution')
    return outputs


@dataclass(frozen=True)
class MemoryEmotionFeatures:
    memory_id: str
    revision: int
    features: EmotionFeatures

    def __post_init__(self):
        if (not _text(self.memory_id) or type(self.revision) is not int or self.revision < 1
                or not isinstance(self.features, EmotionFeatures)):
            raise ValueError('emotion memory projection requires id, revision and features')


@dataclass(frozen=True)
class EmotionMatch:
    status: str
    similarity: float | None = None


class EmotionVectorBridge:
    """Read precomputed features by exact memory revision, never run inference.

    min_confidence must be supplied after calibration for the selected model.
    The host owns the projection cache and its delete/revision invalidation.
    """
    def __init__(self, lookup: Callable[[str, int], MemoryEmotionFeatures | None], *, min_confidence: float):
        if not callable(lookup) or not _number(min_confidence, 0, 1):
            raise ValueError('emotion bridge requires lookup and calibrated min_confidence')
        self.lookup = lookup
        self.min_confidence = float(min_confidence)

    def _usable(self, feature):
        if feature.vector is None or feature.confidence is None:
            return 'unknown'
        if feature.confidence <= 0 or feature.confidence < self.min_confidence:
            return 'low_confidence'
        return ''

    def compare(self, context, memory_id, revision, requester):
        if context is None:
            return EmotionMatch('no_context')
        if not isinstance(context, EmotionFeatures):
            return EmotionMatch('invalid_context')
        if not requester or context.speaker_id != requester:
            return EmotionMatch('speaker_mismatch')
        status = self._usable(context)
        if status:
            return EmotionMatch(status)
        if not _text(memory_id) or type(revision) is not int or revision < 1:
            return EmotionMatch('missing_revision')
        try:
            record = self.lookup(memory_id, revision)
        except Exception:
            # Provider exceptions can contain raw text, URLs or credentials.
            return EmotionMatch('lookup_error')
        if record is None:
            return EmotionMatch('missing_features')
        if not isinstance(record, MemoryEmotionFeatures):
            return EmotionMatch('invalid_features')
        if record.memory_id != memory_id or record.revision != revision:
            return EmotionMatch('stale_revision')
        feature = record.features
        if feature.identity != context.identity:
            return EmotionMatch('incompatible_model')
        status = self._usable(feature)
        if status:
            return EmotionMatch(status)
        left_norm, right_norm = math.hypot(*context.vector), math.hypot(*feature.vector)
        cosine = math.fsum((a / left_norm) * (b / right_norm)
                           for a, b in zip(context.vector, feature.vector))
        return EmotionMatch('ok', max(-1.0, min(1.0, cosine)))
