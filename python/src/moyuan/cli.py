import argparse
import json
import os
from pathlib import Path
import signal
import tempfile
import time
from . import MemoryService, HumanMessage
from .version import __version__


def main():
    from .scripts.memory_engine import force_utf8_stdio
    force_utf8_stdio()
    parser = argparse.ArgumentParser(description=f'墨渊 {__version__} — modular memory and adaptive RAG')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('demo')
    for cmd in ('status', 'drain', 'worker', 'maintain', 'review', 'mcp'):
        p = sub.add_parser(cmd)
        p.add_argument('--db', required=True)
        p.add_argument('--config', help='explicit moyuan.json for a standalone configured worker')
        if cmd == 'mcp':
            p.add_argument('--scope', required=True, help='host-verified channel/profile scope')
            p.add_argument('--author', required=True, help='host-verified user identity')
            p.add_argument('--allow-write', action='store_true', help='opt in to memory.remember')
            p.add_argument('--allow-forget', action='store_true', help='opt in to destructive memory.forget')
    p = sub.add_parser('approve')
    p.add_argument('--db', required=True)
    p.add_argument('--key', required=True)
    p = sub.add_parser('hermes-install')
    p.add_argument('--home', required=True)
    p.add_argument('--root', required=True)
    p.add_argument('--apply', action='store_true', help='otherwise print plan only')
    p = sub.add_parser('hermes-rollback')
    p.add_argument('--manifest', required=True)
    p = sub.add_parser('doctor')
    p.add_argument('--home', required=True)
    p.add_argument('--root', required=True)
    args = parser.parse_args()
    if args.command == 'demo':
        with tempfile.TemporaryDirectory() as tmp:
            service = MemoryService(Path(tmp) / 'memory.db')
            try:
                for i, text in enumerate(('我喜欢茶', '我喜欢咖啡', '我住在北京', '我现在住在上海', '不要主动提父亲病情', '我对老板很生气', '我不讨厌你')):
                    service.ingest(HumanMessage(str(i), 'demo', 'human-A', text, time.time() + i))
                service.drain()
                result = {'owner_context': service.context('demo', 'human-A', '喜欢什么，住在哪里').text,
                          'other_context': service.context('demo', 'human-B', '喜欢什么，住在哪里').text,
                          'status': service.status()}
            finally:
                service.shutdown()
    elif args.command == 'hermes-install':
        from .install import apply_install, install_plan, sha
        if args.apply:
            result = apply_install(args.home, args.root)
        else:
            result = {'plan': [{'path': e['path'], 'before_sha256': sha(e['before']) if e['before'] is not None else None,
                                'after_sha256': sha(e['after'])} for e in install_plan(args.home, args.root)],
                      'note': 'Use --apply to back up, disable built-in stores, register provider and patch mandatory state. Does not restart Hermes.'}
    elif args.command == 'hermes-rollback':
        from .install import rollback
        result = rollback(args.manifest)
    elif args.command == 'doctor':
        from .install import hook_kind, yaml_module
        yaml = yaml_module()
        home, root = Path(args.home), Path(args.root)
        config = yaml.safe_load((home / 'config.yaml').read_text(encoding='utf-8')) or {}
        memory = config.get('memory', {})
        from importlib.util import find_spec
        kind = hook_kind((root / 'agent/turn_context.py').read_text(encoding='utf-8'))
        result = {'provider_selected': memory.get('provider') == 'moyuan',
                  'native_memory_disabled': memory.get('memory_enabled') is False,
                  'native_user_profile_disabled': memory.get('user_profile_enabled') is False,
                  'mandatory_state_hook': kind in ('current', '2.1', '2.2'),
                  'hook_version': kind,
                  'hook_migration_available': kind in ('2.1', '2.2'),
                  'package_importable': bool(find_spec('moyuan')),
                  'native_files_preserved': [str(p) for p in (home / 'memories').glob('*.md')],
                  'live_model_or_gateway_tested': False}
    else:
        if getattr(args, 'config', None):
            from .configuration import configured_service
            service = configured_service(args.db, json.loads(Path(args.config).read_text(encoding='utf-8')), lambda key: os.environ.get(key, ''))
        else:
            service = MemoryService(args.db)
        if args.command == 'worker':
            service.start()
            try:
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                service.shutdown()
            result = service.status()
        elif args.command == 'mcp':
            from .mcp_server import MCPServer
            server = MCPServer(service, scope=args.scope, author=args.author,
                               allow_write=args.allow_write, allow_forget=args.allow_forget)
            try:
                server.serve_stdio()
            finally:
                service.shutdown()
            return
        elif args.command == 'review':
            with service.store.engine() as engine:
                result = [dict(row) for row in engine.db.execute("SELECT key,origin,payload,proposal,error FROM my_inbox WHERE status IN ('review','dead') ORDER BY at LIMIT 100")]
        elif args.command == 'approve':
            result = {'approved': service.approve(args.key)}
        elif args.command == 'drain':
            result = {'processed': service.drain(), **service.status()}
        elif args.command == 'maintain':
            result = {'ran': service.maintain(force=True), **service.status()}
        else:
            result = service.status()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.command == 'doctor' and not all(result[k] for k in ('provider_selected', 'native_memory_disabled', 'native_user_profile_disabled', 'mandatory_state_hook', 'package_importable')):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
