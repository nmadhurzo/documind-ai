"""Password hashing and JWT access tokens.

Passwords: stored as Argon2 hashes (winner of the Password Hashing Competition).
Hashing is one-way and deliberately slow + memory-hungry, which makes brute-
forcing leaked hashes expensive. Each hash includes a random salt, so two users
with the same password get different hashes.

Tokens: after login the client gets a JWT (JSON Web Token): a small signed
document {"sub": user_id, "exp": expiry}. The server verifies the signature with
JWT_SECRET_KEY, so a token can't be forged or edited, and no session table is
needed. Tokens expire after ACCESS_TOKEN_EXPIRE_MINUTES.
"""

import uuid
from datetime import UTC, datetime, timedelta

import jwt
from pwdlib import PasswordHash

_password_hash = PasswordHash.recommended()  # Argon2id with safe parameters

# Used to keep login timing identical whether or not the email exists, so an
# attacker can't discover registered emails by measuring response time.
DUMMY_PASSWORD_HASH = _password_hash.hash("not-a-real-password-just-for-timing")


def hash_password(password: str) -> str:
    return _password_hash.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    return _password_hash.verify(password, password_hash)


def create_access_token(user_id: uuid.UUID, secret: str, algorithm: str, expires_minutes: int) -> str:
    now = datetime.now(UTC)
    payload = {"sub": str(user_id), "iat": now, "exp": now + timedelta(minutes=expires_minutes)}
    return jwt.encode(payload, secret, algorithm=algorithm)


def decode_access_token(token: str, secret: str, algorithm: str) -> uuid.UUID | None:
    """The user id inside a valid, unexpired token; None for anything else."""
    try:
        payload = jwt.decode(token, secret, algorithms=[algorithm], options={"require": ["exp", "sub"]})
        return uuid.UUID(payload["sub"])
    except (jwt.PyJWTError, ValueError):
        return None
