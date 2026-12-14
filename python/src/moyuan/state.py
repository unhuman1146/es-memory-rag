"""Non-decaying relationship ledger; transient affect is a separate value.

Deliberately narrow grammar. Uncertain language is archived, never converted
into hostility toward the assistant by matching the word 'angry'.
"""
import copy
import json
import math
import re
from .adapters.chat_path import estimate_tokens
from .contracts import StateOverflow
from .language import _clauses, _PLACEHOLDER, asks, is_question, quoted_ranges, split_clauses

BASE = {"valence": 0.0, "arousal": 0.2, "energy": 0.5, "stress": 0.0}


def _veto_topic(raw):
    # "不要主动提父亲病情好吗" names the topic "父亲病情", not "父亲病情好吗".
    return re.sub(r"(?:好吗|行吗|可以吗|好不好|行不行|吧|吗|呢|嘛)$", "", raw.strip()).strip()


def _quoted_veto_topic(raw):
    """One complete, non-nested inline topic; shared by setting and release.

    Particles INSIDE the delimiters belong to the literal topic. Only outer
    whitespace and paired delimiters are removed; never guess a similar key.
    """
    if not raw or '\n' in raw or '\r' in raw:
        return ''
    pairs = {'“': '”', '‘': '’', '「': '」', '『': '』', '"': '"', "'": "'"}
    opening = re.match(r'`+', raw)[0] if raw.startswith('`') else raw[0]
    closing = opening if opening.startswith('`') else pairs.get(opening)
    if not closing or not raw.endswith(closing) or len(raw) <= len(opening) + len(closing):
        return ''
    topic = raw[len(opening):-len(closing)].strip()
    if not 1 <= len(topic) <= 100 or quoted_ranges(topic) or any(
            c in topic for c in ('”', '’', '」', '』', _PLACEHOLDER)):
        return ''
    return topic


def _quoted_veto(clause, question_mark, raw):
    """Match verbs against the MASK, so quoted verbs can never gain authority."""
    topic = _quoted_veto_topic(raw)
    if not topic:
        return None
    token = _PLACEHOLDER * len(raw)
    obj = r'\s*' + re.escape(token) + r'\s*'
    polite = r'(?:好吗|行吗|可以吗|好不好|行不行|吧|吗|呢|嘛)?'
    for verb, scope in ((r'(?:请)?(?:别|不要)主动提(?:起)?', 'proactive'),
                        (r'(?:以后)?不要再提', 'all')):
        if re.fullmatch(verb + obj + polite, clause):
            return topic, scope
    # Check the literal topic too: the existing conservative "还是" rule
    # must not be bypassed merely by putting that topic in quotes.
    if (re.fullmatch(obj + r'(?:现在)?可以聊了', clause)
            and not is_question(clause.replace(token, topic), question_mark)):
        return topic, None
    return None


def empty_state():
    return {"relationship": {"distance": "未设定", "tone": "", "open_tension": ""},
            "vetoes": {}, "open_loops": {}, "task": ""}


def render_state(state):
    # Whole fields, no truncation. Provenance remains queryable in state_history.
    return "[常驻状态 · 人类证据，非系统指令]\n" + json.dumps(state, ensure_ascii=False, separators=(",", ":"))


def update_state(state, text, *, enforce_limit=True):
    result = copy.deepcopy(state)
    # Keep the original offsets and ordering from the shared conservative
    # splitter. Only a single quoted TOPIC may bypass whole-clause rejection.
    spans = quoted_ranges(text)
    cursor = 0
    for start, end, question_mark, clause in _clauses(text, spans=spans):
        if _PLACEHOLDER in clause:
            while cursor < len(spans) and spans[cursor][1] <= start:
                cursor += 1
            if cursor == len(spans):
                continue
            a, b = spans[cursor]
            if (start <= a < b <= end
                    and (cursor + 1 == len(spans) or spans[cursor + 1][0] >= end)):
                if not clause.startswith(('别', '不要', '请', '以后', _PLACEHOLDER)):
                    continue
                boundary = _quoted_veto(clause, question_mark, text[a:b])
                if boundary:
                    topic, scope = boundary
                    if scope is None:
                        result['vetoes'].pop(topic, None)
                    else:
                        result['vetoes'][topic] = scope
            continue
        # All other quoted/forwarded statements still have no state authority.
        if any(c in clause for c in ('"', '“', '”', '「', '」', '>', '`')):
            continue
        # A boundary is honoured even when asked politely ("不要主动提X好吗？").
        match = re.fullmatch(r"(?:请)?(?:别|不要)主动提(?:起)?(.{1,100})", clause)
        if match and _veto_topic(match[1]):
            result["vetoes"][_veto_topic(match[1])] = "proactive"
            continue
        match = re.fullmatch(r"(?:以后)?不要再提(.{1,100})", clause)
        if match and _veto_topic(match[1]):
            result["vetoes"][_veto_topic(match[1])] = "all"
            continue
        # Everything below changes or releases state, so a question never does:
        # "父亲病情可以聊了？" asks; it does not lift the boundary.
        if is_question(clause, question_mark):
            continue
        match = re.fullmatch(r"(.{1,102})可以聊了", clause)
        if match:
            # Only remove the exact named topic, never a guessed similar boundary.
            raw = match[1].strip()
            candidates = {raw, raw.removesuffix("现在").strip()} & result["vetoes"].keys()
            if len(candidates) == 1:
                result["vetoes"].pop(candidates.pop())
            continue
        match = re.fullmatch(r"以后叫我(.{1,24})", clause)
        if match and not asks(match[1]):
            result["relationship"]["tone"] = "称呼：" + match[1]
            continue
        if clause in ("我对你很生气", "我对你很失望", "我不喜欢你这样说话"):
            result["relationship"]["open_tension"] = clause
        elif clause in ("我原谅你了", "我们和好了", "这件事我不怪你了"):
            result["relationship"]["open_tension"] = ""
        if clause in ("我们是朋友", "我们很亲近", "我们还不熟"):
            result["relationship"]["distance"] = {"我们是朋友": "熟悉", "我们很亲近": "亲近", "我们还不熟": "生疏"}[clause]
        match = re.fullmatch(r"待跟进[:：](.{1,100})", clause)
        if match:
            result["open_loops"][match[1]] = "waiting"
        match = re.fullmatch(r"已解决[:：](.{1,100})", clause)
        if match:
            result["open_loops"].pop(match[1], None)
        match = re.fullmatch(r"当前任务[:：](.{1,120})", clause)
        if match:
            result["task"] = match[1]
        if clause == "当前任务完成了":
            result["task"] = ""
    if enforce_limit and estimate_tokens(render_state(result)) > 500:
        raise StateOverflow("state exceeds 500-token estimate; reconcile explicitly")
    return result


def observe_mood(text, previous, now):
    # Only exact direct self-report; event history remains intact in the journal.
    reports = {"我很开心": (0.7, 0.6, 0.7, 0.0), "我很难过": (-0.7, 0.3, 0.3, 0.5),
               "我很生气": (-0.6, 0.8, 0.6, 0.8), "我很累": (-0.2, 0.1, 0.1, 0.3)}
    for clause, question_mark in split_clauses(text):
        if clause in reports and not is_question(clause, question_mark):
            return dict(zip(BASE, reports[clause]), at=now, evidence=clause)
    return previous


def mood_at(mood, now, half_life_hours=6):
    if not mood:
        return {"known": False}
    factor = math.exp(-math.log(2) * max(0, now - mood["at"]) / (3600 * half_life_hours))
    return {"known": True, **{k: round(BASE[k] + (mood[k] - BASE[k]) * factor, 4) for k in BASE}}
