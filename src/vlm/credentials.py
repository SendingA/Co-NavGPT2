"""Load local API credentials without exposing their contents in diagnostics."""
import json
import os
from pathlib import Path
import re

LOCAL_CREDENTIALS_PATH = Path(__file__).resolve().parents[2] / 'configs/vlm.secrets.json'


def read_api_key(key_env):
    """Environment takes precedence; return None when no key has been configured."""
    if not isinstance(key_env, str) or not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', key_env):
        raise ValueError('key_env must be an environment variable name, never the API key itself')
    key = os.environ.get(key_env, '').strip()
    if key:
        return key
    try:
        content = LOCAL_CREDENTIALS_PATH.read_text(encoding='utf-8')
    except FileNotFoundError:
        return None
    except (OSError, UnicodeError):
        raise ValueError('Cannot read configs/vlm.secrets.json; check local file permissions') from None
    try:
        values = json.loads(content)
    except ValueError:
        raise ValueError('Invalid JSON in configs/vlm.secrets.json') from None
    if not isinstance(values, dict):
        raise ValueError('configs/vlm.secrets.json must contain a JSON object')
    key = values.get(key_env, '')
    if not isinstance(key, str):
        raise ValueError('The local API key must be a string')
    return key.strip() or None
