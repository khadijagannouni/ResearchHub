"""Password hashing and secure authentication tokens."""

import hashlib
import hmac
import secrets


MIN_PASSWORD_LENGTH = 12
MAX_PASSWORD_LENGTH = 128

SESSION_DURATION_HOURS = 24

SCRYPT_N = 2 ** 15
SCRYPT_R = 8
SCRYPT_P = 3


def valid_password(password: str) -> bool:

    if not MIN_PASSWORD_LENGTH <= len(password) <= MAX_PASSWORD_LENGTH:
        return False

    try:
        password.encode("utf-8")
    except UnicodeError:
        return False

    return True


def derive_password_key(password, salt):

    return hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
        maxmem=64 * 1024 * 1024,
        dklen=32
    )


def hash_password(password: str) -> str:

    if not valid_password(password):

        raise ValueError(
            "Password must contain between 12 and 128 characters"
        )

    salt = secrets.token_bytes(16)

    digest = derive_password_key(
        password,
        salt
    )

    return f"scrypt-v1${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:

    if not valid_password(password):
        return False

    try:

        version, salt_hex, digest_hex = stored_hash.split("$")

        if version != "scrypt-v1":
            return False

        salt = bytes.fromhex(salt_hex)
        expected_digest = bytes.fromhex(digest_hex)

        if len(salt) != 16 or len(expected_digest) != 32:
            return False

        actual_digest = derive_password_key(
            password,
            salt
        )

        return hmac.compare_digest(
            actual_digest,
            expected_digest
        )

    except (ValueError, TypeError, UnicodeError):

        return False


def generate_session_token() -> str:

    return secrets.token_urlsafe(32)


def hash_session_token(token: str) -> str:

    return hashlib.sha256(
        token.encode("utf-8")
    ).hexdigest()


# Used to reduce timing differences for nonexistent accounts.
DUMMY_PASSWORD_HASH = hash_password(
    secrets.token_urlsafe(32)
)
