"""可选 Bearer 身份映射。生产模式必须配置，开发模式限本机部署。"""
import hashlib
import hmac
import json
import os


def identity(authorization):
    raw = os.getenv('ECHOMIND_API_TOKENS', '').strip()
    if not raw:
        if os.getenv('ECHOMIND_ENV', 'development') == 'production':
            # 生产环境：没有配置 Token，就抛出异常
            raise ValueError('production 模式必须设置 ECHOMIND_API_TOKENS')
        # 开发环境：没有配置 Token，返回 None，表示未启用身份认证。
        return None
    entries = json.loads(raw)
    if not isinstance(entries, dict) or not entries:
        raise ValueError('ECHOMIND_API_TOKENS 必须为非空对象')
    for token, account in entries.items():
        if len(token) < 24 or not isinstance(account, dict) or not isinstance(account.get('user_id'), str) or not account.get('user_id') or account.get('role') not in ('user', 'admin'):
            raise ValueError('API Token 配置无效')
    # Authorization: Bearer example-token-for-reader-000001
    supplied = authorization[7:] if authorization.startswith('Bearer ') else ''
    # 计算客户端 Token 的摘要
    digest = hashlib.sha256(supplied.encode()).digest()
    for token, account in entries.items():
        # 计算服务端 Token 的摘要，再比较
        if hmac.compare_digest(hashlib.sha256(token.encode()).digest(), digest):
            return account
    return {}
