"""Customer accounts for the web app: sign up, log in, and a signed session cookie.

Accounts live in data/users.json with PBKDF2 password hashes; the cookie is signed with a secret
kept in data/session.key (made on first run). The first account to sign up is the owner. After that,
signing up needs the access code from the ATLAS_SIGNUP_CODE environment variable (or
`auth.signup_code` in config.yaml); with no code set, sign-ups are closed.
"""
import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import time

from .config import PROJECT_DIR

DATA_DIR = os.path.join(PROJECT_DIR, "data")
USERS_FILE = os.path.join(DATA_DIR, "users.json")
KEY_FILE = os.path.join(DATA_DIR, "session.key")
COOKIE = "atlas_session"
SESSION_DAYS = 14
EMAIL = re.compile(r"^[^@\s]{1,64}@[^@\s]{1,190}\.[^@\s]{2,}$")
ITER = 200_000


class Auth:
    def __init__(self, signup_code=""):
        os.makedirs(DATA_DIR, exist_ok=True)
        self.lock = threading.Lock()
        self.signup_code = os.environ.get("ATLAS_SIGNUP_CODE") or signup_code or ""
        if not os.path.exists(KEY_FILE):
            with open(KEY_FILE, "wb") as f:
                f.write(secrets.token_bytes(32))
        with open(KEY_FILE, "rb") as f:
            self.key = f.read()
        self.fails = {}                   # ip -> [count, first_time]: slows down password guessing

    # ---------- users ----------
    def _users(self):
        if not os.path.exists(USERS_FILE):
            return {}
        with open(USERS_FILE, encoding="utf-8") as f:
            return json.load(f)

    def _save(self, users):
        tmp = USERS_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(users, f, indent=2)
        os.replace(tmp, USERS_FILE)

    @staticmethod
    def _hash(password, salt):
        return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, ITER).hex()

    def needs_code(self):
        return bool(self._users())

    def signup(self, name, email, password, company="", code=""):
        email = (email or "").strip().lower()
        name = (name or "").strip()[:80]
        if not name:
            raise ValueError("Please enter your name.")
        if not EMAIL.match(email):
            raise ValueError("Please enter a valid email address.")
        if len(password or "") < 8:
            raise ValueError("Password must be at least 8 characters.")
        with self.lock:
            users = self._users()
            invite = users.get(email) if users.get(email) and not users[email].get("hash") else None
            if users and not invite:      # only the first account and invited emails skip the access code
                if not self.signup_code:
                    raise PermissionError("Sign-ups are closed. Ask your account owner for an invite.")
                if not hmac.compare_digest((code or "").strip(), self.signup_code):
                    raise PermissionError("That access code isn't right.")
            if email in users and not invite:
                raise ValueError("An account with that email already exists. Log in instead.")
            salt = secrets.token_bytes(16)
            role = invite["role"] if invite else ("owner" if not users else "member")
            users[email] = {**(invite or {}), "name": name, "company": (company or "").strip()[:120],
                            "salt": salt.hex(), "hash": self._hash(password, salt), "role": role,
                            "created": int(time.time())}
            self._save(users)
        return self.public(email, users[email])

    def login(self, email, password, ip=""):
        f = self.fails.get(ip)
        if f and f[0] >= 8 and time.time() - f[1] < 900:
            raise PermissionError("Too many attempts. Try again in a few minutes.")
        email = (email or "").strip().lower()
        u = self._users().get(email)
        ok = (u is not None and u.get("hash")
              and hmac.compare_digest(self._hash(password or "", bytes.fromhex(u["salt"])), u["hash"]))
        if not ok:
            if not f or time.time() - f[1] >= 900:
                f = self.fails[ip] = [0, time.time()]
            f[0] += 1
            raise PermissionError("Wrong email or password.")
        if u.get("disabled"):
            raise PermissionError("This account is disabled. Ask your account owner.")
        self.fails.pop(ip, None)
        with self.lock:
            users = self._users()
            if email in users:
                users[email]["last_login"] = int(time.time())
                self._save(users)
        return self.public(email, u)

    @staticmethod
    def public(email, u):
        return {"email": email, "name": u["name"], "company": u.get("company", ""), "role": u.get("role", "member")}

    # ---------- user management (owners and admins) ----------
    ROLES = ("owner", "admin", "member", "viewer")
    MANAGERS = ("owner", "admin")

    @classmethod
    def can_manage(cls, user):
        return bool(user) and user.get("role") in cls.MANAGERS

    def list_users(self):
        out = []
        for email, u in self._users().items():
            out.append({"email": email, "name": u.get("name", ""), "company": u.get("company", ""),
                        "role": u.get("role", "member"), "disabled": bool(u.get("disabled")),
                        "invited": not u.get("hash"), "created": u.get("created", 0),
                        "last_login": u.get("last_login", 0), "invited_by": u.get("invited_by", "")})
        order = {r: i for i, r in enumerate(self.ROLES)}
        return sorted(out, key=lambda x: (x["invited"], order.get(x["role"], 9), x["email"]))

    def _check_role(self, actor, role):
        if role not in self.ROLES:
            raise ValueError("Unknown role.")
        if role == "owner" and actor.get("role") != "owner":
            raise PermissionError("Only an owner can make someone an owner.")

    def _owners_left(self, users, without=None):
        return sum(1 for e, u in users.items() if e != without and u.get("role") == "owner"
                   and u.get("hash") and not u.get("disabled"))

    def invite(self, actor, email, role="member", name=""):
        """Adds an email that may sign up without the access code; they choose their own password."""
        email = (email or "").strip().lower()
        if not EMAIL.match(email):
            raise ValueError("Please enter a valid email address.")
        self._check_role(actor, role)
        with self.lock:
            users = self._users()
            if email in users:
                raise ValueError("That email already has an account or invite.")
            users[email] = {"name": (name or "").strip()[:80], "role": role, "created": int(time.time()),
                            "invited_by": actor["email"]}
            self._save(users)
        return self.list_users()

    def update_user(self, actor, email, changes):
        email = (email or "").strip().lower()
        with self.lock:
            users = self._users()
            u = users.get(email)
            if u is None:
                raise ValueError("No such user.")
            if u.get("role") == "owner" and actor.get("role") != "owner":
                raise PermissionError("Only an owner can change an owner.")
            if "role" in changes:
                role = changes["role"]
                self._check_role(actor, role)
                if email == actor["email"] and role != actor["role"]:
                    raise ValueError("You can't change your own role.")
                if u.get("role") == "owner" and role != "owner" and not self._owners_left(users, email):
                    raise ValueError("There must always be at least one owner.")
                u["role"] = role
            if "disabled" in changes:
                off = bool(changes["disabled"])
                if email == actor["email"] and off:
                    raise ValueError("You can't disable yourself.")
                if off and u.get("role") == "owner" and not self._owners_left(users, email):
                    raise ValueError("There must always be at least one active owner.")
                u["disabled"] = off
                u["sv"] = u.get("sv", 0) + 1          # signs them out everywhere
            if "name" in changes:
                u["name"] = str(changes["name"] or "").strip()[:80] or u.get("name", "")
            if changes.get("password"):
                if len(changes["password"]) < 8:
                    raise ValueError("Password must be at least 8 characters.")
                salt = secrets.token_bytes(16)
                u["salt"], u["hash"] = salt.hex(), self._hash(changes["password"], salt)
                u["sv"] = u.get("sv", 0) + 1
            if changes.get("sign_out"):
                u["sv"] = u.get("sv", 0) + 1
            self._save(users)
        return self.list_users()

    def delete_user(self, actor, email):
        email = (email or "").strip().lower()
        with self.lock:
            users = self._users()
            u = users.get(email)
            if u is None:
                raise ValueError("No such user.")
            if email == actor["email"]:
                raise ValueError("You can't remove yourself.")
            if u.get("role") == "owner":
                if actor.get("role") != "owner":
                    raise PermissionError("Only an owner can remove an owner.")
                if not self._owners_left(users, email):
                    raise ValueError("There must always be at least one owner.")
            del users[email]
            self._save(users)
        return self.list_users()

    # ---------- sessions ----------
    def _sign(self, msg):
        return hmac.new(self.key, msg.encode("utf-8"), hashlib.sha256).hexdigest()

    def make_cookie(self, email, secure):
        exp = int(time.time()) + SESSION_DAYS * 86400
        sv = self._users().get(email, {}).get("sv", 0)          # bumped on disable / password reset
        payload = base64.urlsafe_b64encode(f"{email}|{exp}|{sv}".encode()).decode().rstrip("=")
        val = f"{payload}.{self._sign(payload)}"
        return (f"{COOKIE}={val}; Path=/; HttpOnly; SameSite=Lax; Max-Age={SESSION_DAYS * 86400}"
                + ("; Secure" if secure else ""))

    @staticmethod
    def clear_cookie():
        return f"{COOKIE}=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0"

    def user_from(self, cookie_header):
        """The logged-in user for a request's Cookie header, or None."""
        for part in (cookie_header or "").split(";"):
            k, _, v = part.strip().partition("=")
            if k != COOKIE or "." not in v:
                continue
            payload, sig = v.rsplit(".", 1)
            if not hmac.compare_digest(sig, self._sign(payload)):
                return None
            try:
                parts = base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)).decode().split("|")
                email, exp = parts[0], int(parts[1])
                sv = int(parts[2]) if len(parts) > 2 else 0     # cookies from before session versions = 0
            except (ValueError, UnicodeDecodeError, IndexError):
                return None
            if exp < time.time():
                return None
            u = self._users().get(email)
            if not u or not u.get("hash") or u.get("disabled") or u.get("sv", 0) != sv:
                return None
            return self.public(email, u)
        return None
