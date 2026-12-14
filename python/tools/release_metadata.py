"""Generate release records only from a matching, successful test log and JSON.

Run tests/run.py first. Missing optional SDKs are recorded, never inferred tested.
Use --require-full when a release policy also requires full scope and no skips.
"""
import argparse
import ast
from datetime import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform

ROOT = Path(__file__).resolve().parents[1]
SDK_FILES = ('agent/memory_provider.py', 'agent/memory_manager.py', 'agent/turn_context.py',
             'agent/agent_init.py', 'agent/memory_manager_tools.py',
             'plugins/memory/__init__.py', 'tools/memory_tool.py')


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def input_files(root):
    paths = [root / name for name in ('pyproject.toml', 'requirements-test.txt')]
    for name in ('src', 'tests', 'tools', 'examples'):
        paths.extend(p for p in (root / name).rglob('*') if p.is_file()
                     and '__pycache__' not in p.parts and p.suffix != '.pyc'
                     and not any(part.endswith('.egg-info') for part in p.parts))
    return {p.relative_to(root).as_posix(): sha256(p) for p in sorted(paths) if p.is_file()}


def source_version(root):
    for node in ast.parse((root / 'src/moyuan/version.py').read_text(encoding='utf-8')).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == '__version__'
                                               for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError('source version is missing')


def validate_result(root, require_full=False):
    if source_version(root).split('.')[:2] != ['2', '4']:
        raise ValueError('user version lock: remain on 2.4.x until a separately reviewed breakthrough')
    result = json.loads((root / 'test-results.json').read_text(encoding='utf-8'))
    if result.get('schema') != 2 or not result.get('run_id'):
        raise ValueError('test evidence is legacy or incomplete; rerun tests/run.py')
    if result.get('version') != source_version(root):
        raise ValueError('test evidence version does not match source')
    if not result.get('inputs_stable') or result.get('input_files') != input_files(root):
        raise ValueError('source/test/tool inputs changed; rerun tests/run.py')
    log_path = root / 'test-run.log'
    if result.get('log_sha256') != sha256(log_path):
        raise ValueError('test-run.log does not match test-results.json')
    log = log_path.read_text(encoding='utf-8')
    run_id = result['run_id']
    if (log.splitlines().count('MOYUAN TEST RUN ' + run_id) != 1
            or log.splitlines().count('MOYUAN TEST RUN COMPLETE ' + run_id) != 1):
        raise ValueError('test log run identity or completion marker is invalid')
    started = datetime.fromisoformat(result['started_utc'])
    finished = datetime.fromisoformat(result['finished_utc'])
    if started.tzinfo is None or finished.tzinfo is None or finished < started:
        raise ValueError('test run times must be ordered timezone-aware timestamps')
    counts = [result.get(k) for k in ('run', 'passed', 'failures', 'errors')]
    if any(type(n) is not int or n < 0 for n in counts) or counts[0] <= 0:
        raise ValueError('test counts are invalid or no tests ran')
    skipped = result.get('skipped')
    if not isinstance(skipped, list) or counts[0] != sum(counts[1:]) + len(skipped):
        raise ValueError('test counts do not reconcile')
    if result.get('exit_code') != 0 or result['failures'] or result['errors']:
        raise ValueError('test evidence contains a failure or runner error')
    if result.get('scope') not in ('full', 'new-only'):
        raise ValueError('test scope is missing or invalid')
    if require_full and (result['scope'] != 'full' or skipped):
        raise ValueError('--require-full requires full scope and zero skipped tests')
    return result


def sdk_fingerprint(sdk_path):
    if not sdk_path:
        return {'status': 'not_configured', 'files': {},
                'note': 'HERMES_SDK unset; no SDK compatibility or live integration claim.'}
    sdk = Path(sdk_path)
    files = {rel: sha256(sdk / rel) for rel in SDK_FILES if (sdk / rel).is_file()}
    missing = [rel for rel in SDK_FILES if rel not in files]
    return {'status': 'incomplete' if missing else 'source_fingerprinted',
            'method': 'local SDK source SHA-256; fingerprints alone do not prove execution',
            'files': files, 'missing_files': missing}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def generate(root=ROOT, require_full=False):
    root = Path(root)
    result = validate_result(root, require_full)
    compatibility = sdk_fingerprint(os.environ.get('HERMES_SDK'))
    versions = {'python': platform.python_version(), 'os': platform.platform()}
    for name in ('jieba', 'numpy', 'usearch', 'PyYAML', 'ruamel.yaml'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    base_path = root / 'BASELINE.json'
    changes = []
    if base_path.is_file():
        base = json.loads(base_path.read_text(encoding='utf-8'))
        missing = []
        for rel, before in base['original_files'].items():
            target = root / 'src/moyuan' / rel
            if Path(rel).name.startswith('test_'):
                target = root / 'tests/baseline' / Path(rel).name
            if not target.is_file():
                missing.append(rel)
            elif sha256(target) != before:
                changes.append(rel)
        base['modified_original_files'] = changes
        base['missing_original_files'] = missing
        write_json(base_path, base)
    write_json(root / 'compatibility.json', compatibility)
    evidence = {'version': result['version'], 'test_run_id': result['run_id'],
                'status': 'complete_recorded_suite' if result['scope'] == 'full' and not result['skipped']
                          else 'recorded_suite_with_coverage_gaps',
                'test_log_sha256': result['log_sha256'], 'environment': versions,
                'hermes_sdk': compatibility, 'scope': result['scope'],
                'skipped': result['skipped'],
                'external_benchmarks': 'Separate evidence; historical files are not rerun by this command.'}
    write_json(root / 'release-evidence.json', evidence)
    lines = [f"# 墨渊 {result['version']} 验证记录", '',
             f"本次记录：**{result['run']} 项测试，{result['passed']} 项通过，"
             f"{result['failures']} 失败、{result['errors']} 错误、{len(result['skipped'])} 跳过**。", '',
             f"- Run ID：`{result['run_id']}`；范围：`{result['scope']}`。",
             f"- 开始：{result['started_utc']}；结束：{result['finished_utc']}。",
             '- test-results.json 包含输入文件指纹；本工具已核对当前源码、测试、工具、示例和日志。',
             f"- 日志 SHA256：`{result['log_sha256']}`。", '', '## 跳过与覆盖边界', '']
    if result['skipped']:
        lines.extend(f"- `{item['test']}`：{item['reason']}" for item in result['skipped'])
    else:
        lines.append('- 本次所选测试范围无跳过。')
    if result['scope'] != 'full':
        lines.append('- 本次未运行完整基线套件；不能视为全量验证。')
    lines.extend(['- 测试通过只证明日志列出的断言；不据此推断线上 Hermes、真实投递或外部模型质量。',
                  '- SDK 文件指纹只标识本机源码，不证明调用过其 API；实际覆盖以本次逐项日志为准。',
                  '- 历史 GraphRAG/RAPTOR/ColBERT 记录不会由此命令重新执行；日期、改动及限制见各证据文件。',
                  '', '## 生成元数据时的环境', '', '```json',
                  json.dumps(versions, ensure_ascii=False, indent=2), '```', '',
                  '兼容源码指纹见 compatibility.json；原始文件变更见 BASELINE.json；本次记录见 release-evidence.json。'])
    (root / 'VERIFICATION.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return evidence


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-full', action='store_true')
    args = parser.parse_args(argv)
    try:
        evidence = generate(require_full=args.require_full)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f'release evidence rejected: {exc}\n')
    print(json.dumps({'version': evidence['version'], 'status': evidence['status'],
                      'test_run_id': evidence['test_run_id']}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
