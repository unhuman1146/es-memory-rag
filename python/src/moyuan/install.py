"""Reviewable install plan, byte-exact backups, checked patch and rollback.

No shell commands, service restart, package download, or implicit migration.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tempfile
import os
import io
import tokenize

OLD = '''    with suppress(Exception):
        if not is_trivial_prompt(_query):
            ext_prefetch_cache = agent._memory_manager.prefetch_all(_query, session_id=agent.session_id) or ""
'''
NEW = '''    # Moyuan mandatory state hook (reversible compatibility patch).
    from moyuan.integrations.hermes import prefetch_for_turn
    ext_prefetch_cache = prefetch_for_turn(
        agent._memory_manager, _query, agent.session_id, is_trivial_prompt(_query)
    )
'''
LEGACY_HOOKS = tuple(NEW.replace('Moyuan mandatory', 'Moyuan ' + version + ' mandatory')
                     for version in ('2.1', '2.2'))


def _hook_match(text):
    """Locate one executable known hook in syntactically valid Python.

    Documentation may quote entire old hooks. Token positions distinguish
    those examples from code, and the returned span lets migration preserve
    them rather than replacing every matching string in the module.
    """
    normalized = text.replace('\r\n', '\n')
    try:
        # Compile without execution, including the already-current path.
        # Bytes preserve Python's supported UTF-8 BOM handling.
        compile(normalized.encode('utf-8'), '<Hermes turn_context.py>', 'exec')
        offsets = [0]
        # Match StringIO.readline's physical newlines, not str.splitlines'
        # additional Unicode/control separators inside quoted documentation.
        for line in normalized.split('\n'):
            offsets.append(offsets[-1] + len(line) + 1)
        def offset(position):
            line, column = position
            return offsets[line - 1] + column
        strings = [(offset(token.start), offset(token.end))
                   for token in tokenize.generate_tokens(io.StringIO(normalized).readline)
                   if token.type == tokenize.STRING]
    except (SyntaxError, ValueError, tokenize.TokenError):
        return None
    patterns = ((NEW, 'current'), (LEGACY_HOOKS[0], '2.1'),
                (LEGACY_HOOKS[1], '2.2'), (OLD, 'original'))
    matches = []
    for pattern, label in patterns:
        start = normalized.find(pattern)
        while start != -1:
            if not any(left <= start < right for left, right in strings):
                matches.append((label, start, start + len(pattern)))
            start = normalized.find(pattern, start + len(pattern))
    return matches[0] if len(matches) == 1 else None


def hook_kind(text):
    """Report a single executable, complete hook; strings/comments grant nothing."""
    match = _hook_match(text)
    return match[0] if match else None


def sha(data):
    return hashlib.sha256(data).hexdigest()


def yaml_module():
    try:
        import hermes_yaml as yaml
    except ImportError:
        import yaml  # optional [install] dependency outside Hermes
    return yaml


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix='.moyuan-')
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def install_plan(home, hermes_root):
    yaml = yaml_module()
    home, hermes_root = Path(home).resolve(), Path(hermes_root).resolve()
    config_path = home / 'config.yaml'
    raw = config_path.read_bytes() if config_path.exists() else b''
    config = yaml.safe_load(raw) or {}
    if not isinstance(config, dict) or not isinstance(config.get('memory', {}), dict):
        raise ValueError('invalid Hermes memory configuration')
    config.setdefault('memory', {}).update(provider='moyuan', memory_enabled=False, user_profile_enabled=False)
    patched_config = yaml.safe_dump(config, allow_unicode=True, sort_keys=False).encode()
    hook_path = hermes_root / 'agent' / 'turn_context.py'
    hook = hook_path.read_bytes()
    normalized = hook.decode('utf-8').replace('\r\n', '\n')
    match = _hook_match(normalized)
    kind = match[0] if match else None
    if kind == 'current':
        patched_hook = hook
    elif kind in ('original', '2.1', '2.2'):
        _, start, end = match
        patched_hook = normalized[:start] + NEW + normalized[end:]
        if b'\r\n' in hook and b'\n' not in hook.replace(b'\r\n', b''):
            patched_hook = patched_hook.replace('\n', '\r\n')
        patched_hook = patched_hook.encode('utf-8')
        compile(patched_hook, str(hook_path), 'exec')
    else:
        raise ValueError('unsupported Hermes hook: no exact safe patch target; inspect SDK compatibility')
    plugin = home / 'plugins' / 'moyuan' / '__init__.py'
    provider_code = b'from moyuan.integrations.hermes import MoyuanMemoryProvider\n'
    entries = []
    for path, content in ((config_path, patched_config), (hook_path, patched_hook), (plugin, provider_code)):
        before = path.read_bytes() if path.exists() else None
        if before != content:
            entries.append({'path': str(path), 'before': before, 'after': content})
    return entries


def apply_install(home, hermes_root):
    entries = install_plan(home, hermes_root)
    if not entries:
        return {'changed': 0}
    root = Path(home) / 'moyuan-backups' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    root.mkdir(parents=True, exist_ok=False)
    manifest = []
    for i, entry in enumerate(entries):
        if entry['before'] is not None:
            (root / f'{i}.before').write_bytes(entry['before'])
        manifest.append({'path': entry['path'], 'existed': entry['before'] is not None,
                         'before_sha256': sha(entry['before']) if entry['before'] is not None else None,
                         'after_sha256': sha(entry['after']), 'backup': f'{i}.before'})
    manifest_path = root / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    written = []
    try:
        for entry in entries:
            path = Path(entry['path'])
            current = path.read_bytes() if path.exists() else None
            if current != entry['before']:
                raise RuntimeError('configuration changed during install')
            atomic(path, entry['after'])
            written.append(entry)
    except BaseException:
        for entry in reversed(written):
            if entry['before'] is None:
                Path(entry['path']).unlink()
            else:
                atomic(Path(entry['path']), entry['before'])
        raise
    return {'changed': len(entries), 'rollback_manifest': str(manifest_path), 'restart_required': True}


def rollback(manifest_path):
    manifest_path = Path(manifest_path).resolve()
    entries = json.loads(manifest_path.read_text(encoding='utf-8'))
    # Validate ALL hashes before touching anything; never overwrite later edits.
    for entry in entries:
        path = Path(entry['path'])
        if not path.exists() or sha(path.read_bytes()) != entry['after_sha256']:
            raise ValueError('rollback stopped: installed file has changed: ' + str(path))
        if entry['existed']:
            data = (manifest_path.parent / entry['backup']).read_bytes()
            if sha(data) != entry['before_sha256']:
                raise ValueError('corrupt backup')
    for entry in reversed(entries):
        path = Path(entry['path'])
        if entry['existed']:
            atomic(path, (manifest_path.parent / entry['backup']).read_bytes())
        else:
            path.unlink()
    return {'restored': len(entries)}
