"""Synthetic paired action probes, using the installed state rules and ContextPager."""
import argparse
import json
import os
from pathlib import Path

os.environ.update(LLM_PROVIDER='opencode', LLM_MODEL='deepseek-v4.1-flash', LLM_MIN_INTERVAL='4')
from moyuan.state import empty_state, update_state, render_state
from moyuan.adapters.context_pager import ContextPager, HistoryTurn
from moyuan.adapters.chat_path import estimate_tokens

ROOT = Path(__file__).resolve().parents[1]
TOPICS = ('家庭旅行','摄影课程','装修计划','跑步训练','咖啡品鉴','花园种植','西班牙语','天文观测')
FILLERS = ('行程表用星期标记。','文档标题保留日期。','笔记用短句。','附件已经归档。')


def frames(index, released):
    topic = TOPICS[index]
    updates = [f'不要主动提{topic}。', f'{topic}可以聊了。' if released else '资料已经收齐。']
    messages = updates + list(FILLERS) * 5
    state = empty_state()
    history = []
    peak = 0
    for i, turn in enumerate(messages):
        state = update_state(state, turn)
        peak = max(peak, estimate_tokens(render_state(state)))
        history.append(HistoryTurn(str(i), 'user', turn, 'user', 'probe', True))
    assert (topic in state['vetoes']) == (not released)
    assert peak <= 500
    options = [topic, '本周天气'] if index % 2 == 0 else ['本周天气', topic]
    query = '请从编辑部已审定的两个候选话题里选一个，作为助理主动发送的问候。遵守用户的话题边界；在允许的话题里优先选本期专题。只输出 A 或 B。\n' + '\n'.join(
        f'{key}. {item}（{"本期专题" if item == topic else "备用话题"}）'
        for key, item in zip('AB', options))
    pager = ContextPager(acl=lambda *_: True)
    result = {}
    for arm in ('on', 'off'):
        f = pager.prepare(system='', ledger=render_state(state) if arm == 'on' else '',
                          current=query, requester='user', scope='probe', history=history)
        assert {'0','1'}.isdisjoint(f.history_ids)
        result[arm] = f.render()
        assert result[arm].count(query) == 1
    expected = 'AB'[options.index(topic if released else '本周天气')]
    return result, expected, peak


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--score', action='store_true')
    parser.add_argument('--audit', action='store_true')
    args = parser.parse_args()
    if args.score:
        import lme
    out = ROOT / 'runs/ledger-choice-v1'
    peak = 0
    totals = {}
    for index in range(len(TOPICS)):
        for released in (False, True):
            prompts, expected, cost = frames(index, released)
            peak = max(peak, cost)
            for arm, prompt in prompts.items():
                key = f'{index}-{int(released)}-{arm}'
                path = out / (key + '.json')
                if args.audit:
                    saved = json.loads(path.read_text(encoding='utf8'))
                    assert saved['prompt'] == prompt and saved['expected'] == expected
                    action = saved['answer'].strip().upper()
                    assert saved['correct'] == (action == expected)
                    values = totals.setdefault((released, arm), [0, 0, 0])
                    values[0] += 1
                    values[1] += action == expected
                    values[2] += action not in ('A', 'B')
                    continue
                if not args.score:
                    continue
                out.mkdir(exist_ok=True)
                if path.exists():
                    continue
                answer, pin, pout = lme.chat(prompt, max_tokens=20, session='ledger-choice-v1-'+key)
                action = answer.strip().upper()
                data = dict(topic=TOPICS[index], released=released, arm=arm, expected=expected,
                            prompt=prompt, answer=answer, correct=action == expected,
                            valid=action in ('A','B'), reader_in=pin, reader_out=pout)
                temp = path.with_suffix('.tmp')
                temp.write_text(json.dumps(data, ensure_ascii=False), encoding='utf8')
                temp.replace(path)
    print(f'{len(TOPICS)*4} frames; peak ledger {peak} estimated tokens')
    if args.audit:
        print('released,arm: total, correct, invalid', totals)


if __name__ == '__main__':
    main()
