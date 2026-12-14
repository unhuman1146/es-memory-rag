"""Small, conservative Chinese text heuristics shared by intake and recall.

These are rules, not a language model. They exist so a question such as
"我住在哪里？" is never stored as the fact "常住=哪里", so quoted or pasted
text is never treated as the speaker's own instruction, and so a boundary
such as "父亲病情" also covers obvious rewordings like "我爸住院了".
"""
import re
import unicodedata

_CLAUSE = re.compile(r'([^。！？!?\n]*)([。！？!?\s]*)')
# 吗/么 make a question on their own; 呢/嘛 only together with a question word
# ("我喜欢咖啡呢" is a statement, "我住在哪里呢" is not).
_STRONG_PARTICLE = re.compile(r'(?:吗|么)[\s~～…\.。]*$')
_WEAK_PARTICLE = re.compile(r'(?:呢|嘛)[\s~～…\.。]*$')
_PARTICLE_ONLY = re.compile(r'^[吗么呢嘛吧啊呀哈~～…\s]+$')
_INTERROGATIVE = re.compile(
    r'什么|啥|哪里|哪儿|哪个|哪些|哪位|哪家|哪座|哪国|哪年|哪天|哪一|谁|几个|几岁|几点|几号|'
    r'多少|怎么|怎样|如何|为什么|为何|是否|是不是|有没有|对不对|好不好|要不要|能不能|可不可以')
_QUOTE_LINE = re.compile(r'^[ \t]*[>＞].*$', re.M)
_PLACEHOLDER = '\ufffc'
_CONFIRM = re.compile(r'(?:好吗|行吗|可以吗|好不好|行不行|对吧|是吧|对不对|是不是|对么|是么)[\s~～…\.。]*$')
_INDEFINITE = re.compile(r'(?:什么|啥|谁|哪里|哪儿)(?:都|也)')


def quoted_ranges(text):
    """Mark original offsets before splitting. Delimiters never create clauses.

    A block quote consumes its entire line, including embedded delimiters.
    Backtick/tilde runs close only with the same character and run length.
    Unclosed quotes/code consume the remainder of the message.
    """
    lines = {m.start(): m.end() for m in _QUOTE_LINE.finditer(text)}
    pairs = {'“': '”', '‘': '’', '「': '」', '『': '』', '"': '"', "'": "'"}
    spans, i = [], 0
    while i < len(text):
        start = i
        if i in lines:
            i = lines[i]
        elif text[i] == '`' or text.startswith('~~~', i):
            run = re.match(r'`+|~+', text[i:])[0]
            end = i + len(run)
            closing = next((m for m in re.finditer(r'`+|~+', text[end:]) if m[0] == run), None)
            i = end + closing.end() if closing else len(text)
        elif text[i] in pairs and not (
                text[i] == "'" and i and i + 1 < len(text)
                and text[i - 1].isascii() and text[i - 1].isalnum()
                and text[i + 1].isascii() and text[i + 1].isalnum()):
            opening, closing = text[i], pairs[text[i]]
            depth, i = 1, i + 1
            while i < len(text) and depth:
                if text[i] == closing:
                    depth -= 1
                elif opening != closing and text[i] == opening:
                    depth += 1
                i += 1
        else:
            i += 1
            continue
        spans.append((start, i))
    return spans


def direct_speech(text, *, spans=None):
    """Offset-preserving mask; a placeholder taints its entire clause."""
    chars = list(text)
    for start, end in (quoted_ranges(text) if spans is None else spans):
        chars[start:end] = [_PLACEHOLDER if c not in '\r\n' else c for c in text[start:end]]
    return ''.join(chars)


def _clauses(text, *, spans=None):
    masked, result = direct_speech(text, spans=spans), []
    for match in _CLAUSE.finditer(masked):
        body, marks = match.groups()
        clause = body.strip()
        question = '?' in marks or '？' in marks
        if not clause:
            if result:
                result[-1][1] = match.end()
                result[-1][2] |= question
            continue
        # A line break is not enough to detach a quoted object or an explicit
        # continuation (comma/colon, "还是...") from its sentence. Preserve
        # that association for both extraction and evidence-span validation.
        if result and not re.search(r'[。！？!?]', masked[result[-1][0]:match.start()]) and (
                result[-1][3].endswith((',', '，', ':', '：'))
                or clause.startswith(('还是', _PLACEHOLDER))):
            result[-1][1] = match.end()
            result[-1][2] |= question
            result[-1][3] += '\n' + clause
            continue
        if result and (_PARTICLE_ONLY.fullmatch(clause) or _CONFIRM.fullmatch(clause)):
            result[-1][1] = match.end()
            result[-1][2] |= question or bool(re.search('[吗么]', clause) or _CONFIRM.fullmatch(clause))
            continue
        result.append([match.start(), match.end(), question, clause])
    return result


def split_clauses(text, *, quoted=False):
    """Split into (clause, question_mark) pairs.

    Quoted material is dropped unless ``quoted=True``. A whole run of closing
    punctuation counts ("可以聊了！？" ends with a question mark), and a
    particle on its own line belongs to the line before ("我们是朋友\\n吗？").
    """
    return [(text[start:end].strip() if quoted else clause, question)
            for start, end, question, clause in _clauses(text)
            if quoted or _PLACEHOLDER not in clause]


def is_question(clause, question_mark=False):
    """A question mark, a trailing 吗/么, or a trailing 呢/嘛 with a question word."""
    text = clause.strip()
    return bool(question_mark or text.endswith(('？', '?')) or _STRONG_PARTICLE.search(text)
                or _CONFIRM.search(text) or '还是' in text
                or (_WEAK_PARTICLE.search(text) and asks(text)))


def asks(value):
    """The value contains an interrogative word, e.g. the object of "我住在哪里"."""
    return bool(_INTERROGATIVE.search(_INDEFINITE.sub('', value)) or '还是' in value)


def _evidence_clauses(text, quote):
    # Evidence has no offset field. Ambiguous repeated evidence is accepted
    # only when ALL occurrences are direct, declarative speech.
    clauses = _clauses(text)
    start = text.find(quote)
    while start >= 0:
        end = start + len(quote)
        yield from (c for c in clauses if c[0] < end and start < c[1])
        start = text.find(quote, start + 1)


def quote_is_question(text, quote):
    """Whether a curator's quoted evidence is, or sits in, a question in ``text``."""
    if is_question(quote):
        return True
    return any(is_question(clause, mark) for _, _, mark, clause in _evidence_clauses(text, quote))


def quote_is_direct(text, quote):
    """Whether the evidence is the speaker's own words, not quoted material."""
    return bool(quote and quote in text) and all(
        _PLACEHOLDER not in clause for _, _, _, clause in _evidence_clauses(text, quote))


def normalize(text):
    return ''.join(unicodedata.normalize('NFKC', text).casefold().split())


# Each group lists interchangeable wordings for one sensitive concept. A
# boundary naming a concept blocks any memory that names it in any wording.
# Over-blocking is the intended failure direction for a human boundary.
_VETO_GROUPS = tuple(tuple(normalize(word) for word in group) for group in (
    ('父亲', '爸爸', '老爸', '我爸', '家父', '爸', '父', '爹'),
    ('母亲', '妈妈', '老妈', '我妈', '家母', '妈', '母', '娘'),
    ('爷爷', '祖父'), ('奶奶', '祖母'), ('外公', '姥爷', '外祖父'), ('外婆', '姥姥', '外祖母'),
    ('丈夫', '老公'), ('妻子', '老婆', '太太'),
    ('孩子', '儿子', '女儿', '小孩'),
    ('病情', '病况', '疾病', '生病', '患病', '病重', '病危', '重病', '大病', '绝症', '病症', '症状',
     '住院', '出院', '病房', '手术', '术后', '医院', '医生', '治疗', '化疗', '放疗', '透析', '吃药',
     '服药', '肿瘤', '复查', '确诊', '诊断', '抢救', 'icu', '癌症', '心脏毛病', '心脏病', '癌', '病'),
    ('抑郁', '抑郁症', '焦虑', '焦虑症', '心理问题', '心理咨询', '精神科'),
    ('自杀', '轻生', '自残', '寻死'),
    ('去世', '过世', '离世', '逝世', '病逝', '死亡', '死了', '葬礼', '丧事', '忌日', '遗体'),
    ('离婚', '分居', '婚变'),
    ('分手', '前任', '前男友', '前女友', '前夫', '前妻'),
    ('失业', '裁员', '辞退', '被开除', '丢了工作', '下岗'),
))
# Compounds in which a one-character wording means something else. They are
# ignored only while checking that one concept ("祖父" is not "父亲").
_NOT_THIS_CONCEPT = {
    0: ('外祖父', '祖父', '师父', '神父', '伯父', '叔父', '姑父', '姨父'),
    1: ('外祖母', '祖母', '伯母', '叔母', '姑母', '姨母', '舅母', '字母', '酵母', '航母', '母校', '母语',
        '分母', '姑娘', '新娘', '伴娘', '老板娘', '娘娘'),
    9: ('毛病', '语病', '通病', '弊病'),
}
_ALIASES = sorted(((word, index) for index, group in enumerate(_VETO_GROUPS) for word in group),
                  key=lambda item: -len(item[0]))
_LEADING = re.compile(r'^(?:我们的|我的|我们|我家|我)?(?:这件|那件|这些|那些)?[的之]*')
_TRAILING = re.compile(r'(?:的事情|的事|的情况|的话题|相关的事|相关|事情|情况|话题|方面|的|事|了|着|过|啦|呀|吧|呢|吗)+$')
_JOINERS = frozenset({'和', '与', '及', '跟', '或'})
_GRAMMAR = re.compile(r'^(?:(?:得了|患有|患上|患了|得|正在|已经|目前|现在|在|有|的|了|被|又|也|还|曾经|曾|和|与|及|跟|或))+$')


def _veto_segments(topic):
    text, segments, literal, position = normalize(topic), [], '', 0

    def flush():
        # Only edge filler is dropped; the inside of a literal stays verbatim.
        rest = _LEADING.sub('', literal, count=1)
        if _GRAMMAR.fullmatch(rest):
            return
        rest = _TRAILING.sub('', rest)
        if rest and rest not in _JOINERS:
            segments.append(('literal', rest))

    while position < len(text):
        for word, group in _ALIASES:
            if text.startswith(word, position):
                flush()
                literal = ''
                segments.append(('group', group))
                position += len(word)
                break
        else:
            literal += text[position]
            position += 1
    flush()
    return segments


def _mentions(group, body):
    # Exclusions disambiguate single-character aliases only. Complete medical
    # words still match even if they contain a locally ambiguous suffix.
    if any(word in body for word in _VETO_GROUPS[group] if len(word) > 1):
        return True
    for word in _NOT_THIS_CONCEPT.get(group, ()):
        body = body.replace(word, ' ')
    return any(word in body for word in _VETO_GROUPS[group] if len(word) == 1)


def veto_blocks(topic, text):
    """Whether a memory ``text`` falls under the human boundary ``topic``.

    Exact substring always matches. Otherwise every recognised concept in the
    topic (any wording) and every unrecognised remainder (literally) must
    appear. Unknown topics therefore keep the original exact behaviour.
    """
    if not topic:
        return False
    if topic in text:
        return True
    body = normalize(text)
    if normalize(topic) in body:
        return True
    segments = _veto_segments(topic)
    if not any(kind == 'group' for kind, _ in segments):
        return False
    for kind, value in segments:
        if kind == 'literal':
            if value not in body:
                return False
        elif not _mentions(value, body):
            return False
    return True
