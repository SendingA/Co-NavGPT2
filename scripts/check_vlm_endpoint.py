#!/usr/bin/env python3
"""Check configuration, list authorized models, or test a generic JSON decision."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.vlm.compatible_api import APIConfig, ENDPOINTS, create_client, load_vlm_settings, request_assignment
from src.vlm.credentials import read_api_key


def main():
    settings = load_vlm_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['compatible', 'codex_api'], default=settings['backend'] if settings['backend'] in ('compatible', 'codex_api') else 'compatible')
    parser.add_argument('--endpoint', choices=list(ENDPOINTS), default=settings['endpoint'])
    parser.add_argument('--base-url', default=None)
    parser.add_argument('--model', default=settings['model'])
    parser.add_argument('--api-key-env', default=settings['key_env'])
    parser.add_argument('--api-mode', choices=['responses', 'chat_completions'], default=settings['api_mode'])
    parser.add_argument('--response-format', choices=['json_schema', 'json_object', 'text'], default=settings['response_format'])
    parser.add_argument('--timeout', type=float, default=settings['timeout'])
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--list-models', action='store_true')
    action.add_argument('--test', action='store_true')
    args = parser.parse_args()
    config = APIConfig(endpoint=args.endpoint, base_url=args.base_url or settings['base_url'] or ENDPOINTS[args.endpoint], model=args.model,
                       key_env=args.api_key_env, api_mode=args.api_mode,
                       response_format=args.response_format, timeout=args.timeout, max_tokens=settings['max_tokens'],
                       reasoning_effort=settings['reasoning_effort'])
    if args.list_models:
        with create_client(config) as client:
            print(json.dumps({'model_ids': [m.id for m in client.models.list().data]}, ensure_ascii=False))
    elif args.test:
        call = request_assignment
        if args.backend == 'codex_api':
            from src.vlm.codex_api import request_assignment as call
        print(json.dumps(call([{'role': 'user', 'content':
            'Synthetic connection test: assign robot_0 to the only available frontier F0. Explain briefly.'}],
            config=config, num_agents=1, frontier_ids=['F0']), ensure_ascii=False, indent=2))
    else:
        print(json.dumps({'backend': args.backend, 'base_url': config.resolved_url(), 'api_mode': config.resolved_mode(),
            'model': config.resolved_model(), 'key_env': config.key_env,
            'key_present': bool(read_api_key(config.key_env)), 'network_requests': 0}, indent=2))


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        from src.vlm.compatible_api import CompatibleAPIError
        # Never print a provider exception body or headers, including list-models.
        message = str(error) if isinstance(error, (CompatibleAPIError, ValueError)) else f'Endpoint check failed ({type(error).__name__}); check model, key, protocol and connectivity'
        print(json.dumps({'ok': False, 'error': message}), file=sys.stderr)
        sys.exit(1)
