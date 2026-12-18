"""Automated tests for authentication, bordered login card UI, chatbot removal, and 6-page navigation."""
from __future__ import annotations

import re
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from FULL_CODE.auth.auth import (
    authenticate_user,
    hash_password,
    load_configured_users,
    save_local_user,
    verify_password,
)


def test_auth_password_hashing_and_verification(tmp_path):
    pw = "SaffronOps#2026"
    h1 = hash_password(pw)
    h2 = hash_password(pw)
    assert h1 != h2
    assert pw not in h1
    assert verify_password(pw, h1) is True
    assert verify_password("WrongPass123", h1) is False

    store = tmp_path / ".vos_auth.json"
    save_local_user("ops_admin", "ops@saffronretail.example", pw, role="Operations Admin", store_path=store)
    users = load_configured_users(store_path=store, secrets_override={})
    assert len(users) >= 1
    assert all(u["password_hash"] != pw for u in users)

    ok_user = authenticate_user("ops_admin", pw, store_path=store, secrets_override={})
    ok_mail = authenticate_user("ops@saffronretail.example", pw, store_path=store, secrets_override={})
    bad_pw = authenticate_user("ops_admin", "badpass", store_path=store, secrets_override={})
    bad_id = authenticate_user("unknown_user", pw, store_path=store, secrets_override={})
    assert ok_user is not None and ok_user["username"] == "ops_admin"
    assert ok_mail is not None and ok_mail["email"] == "ops@saffronretail.example"
    assert "password_hash" not in ok_user
    assert bad_pw is None
    assert bad_id is None


def test_auth_env_configuration(monkeypatch, tmp_path):
    pw = "EnvSecret#99"
    monkeypatch.setenv("VOS_ADMIN_USER", "env_lead")
    monkeypatch.setenv("VOS_ADMIN_EMAIL", "env@saffronretail.example")
    monkeypatch.setenv("VOS_ADMIN_PASSWORD_HASH", hash_password(pw))
    user = authenticate_user("env_lead", pw, store_path=tmp_path / "none.json", secrets_override={})
    assert user is not None
    assert user["username"] == "env_lead"


def test_no_chatbot_or_disallowed_colors_in_ui():
    assert not (ROOT / "dashboard" / "components" / "chatbot_ui.py").exists()
    assert not (ROOT / "FULL_CODE" / "chatbot").exists()

    allowed = {"#172B4D", "#FFFFFF", "#159A91"}
    ui_files = [
        ROOT / "app.py",
        *(ROOT / "dashboard").rglob("*.py"),
    ]
    for path in ui_files:
        text = path.read_text(encoding="utf-8")
        hexes = {h.upper() for h in re.findall(r"#[0-9A-Fa-f]{6}\b", text)}
        assert hexes.issubset(allowed), f"Disallowed hex color(s) {hexes - allowed} in {path}"
        lower = text.lower()
        assert "chatbot_ui" not in lower
        assert "ai assistant" not in lower
        assert "gemini ai ready" not in lower


def test_login_card_layout_all_pages_and_logout(monkeypatch):
    test_pw = "TestOps#2026"
    monkeypatch.setenv("VOS_ADMIN_USER", "test_ops_admin")
    monkeypatch.setenv("VOS_ADMIN_EMAIL", "testops@saffronretail.example")
    monkeypatch.setenv("VOS_ADMIN_PASSWORD_HASH", hash_password(test_pw))

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45)
    at.run()
    assert not at.exception

    # Verify unified bordered login box + welcome + branding, and zero footer/chatbot indicators
    all_md = "\n".join(m.value for m in at.markdown)
    assert "vos-login-header" in all_md
    assert "Voice-of-Store Engine" in all_md
    assert "Saffron Retail Group" in all_md
    assert "Welcome back." in all_md
    assert "Protected local session" not in all_md
    assert "PBKDF2-HMAC-SHA256" not in all_md
    assert "README.md" not in all_md
    assert "AI Assistant" not in all_md
    assert "Gemini AI Ready" not in all_md

    # Verify exact widget sequence inside the bordered container key="vos_login_box"
    login_src = (ROOT / "dashboard" / "pages" / "login_page.py").read_text(encoding="utf-8")
    assert 'st.container(border=True, key="vos_login_box")' in login_src
    idx_user = login_src.index('"Username or Email"')
    idx_pw = login_src.index('"Password"', idx_user)
    idx_show = login_src.index('"Show Password"', idx_pw)
    idx_btn = login_src.index('"Login"', idx_show)
    assert idx_user < idx_pw < idx_show < idx_btn
    assert [t.label for t in at.text_input] == ["Username or Email", "Password"]
    assert [c.label for c in at.checkbox] == ["Show Password"]
    assert [b.label for b in at.button] == ["Login"]

    # Verify Show Password toggles Password input between PASSWORD (1) and DEFAULT (0)
    assert at.text_input(key="vos_login_password").proto.type == 1
    at.checkbox(key="vos_login_show_pw").check().run()
    assert not at.exception
    assert at.text_input(key="vos_login_password").proto.type == 0
    at.checkbox(key="vos_login_show_pw").uncheck().run()
    assert at.text_input(key="vos_login_password").proto.type == 1

    # Sign in and verify redirection to Executive Overview
    at.text_input(key="vos_login_identifier").input("test_ops_admin").run()
    at.text_input(key="vos_login_password").input(test_pw).run()
    at.button(key="vos_login_submit").click().run()
    assert not at.exception
    assert at.session_state["authenticated"] is True

    nav_pages = [
        "Executive Overview",
        "Feedback Intelligence",
        "Emerging Issues",
        "Regional Intelligence",
        "Action Centre",
        "Model Performance",
    ]
    for pg in nav_pages:
        at.sidebar.radio(key="vos_nav_page").set_value(pg).run()
        assert not at.exception, f"Error on page {pg}: {at.exception}"
        page_md = "\n".join(m.value for m in at.markdown)
        btn_labels = [b.label for b in at.button]
        assert "AI Assistant" not in btn_labels
        assert "AI Assistant" not in page_md
        assert "Gemini AI Ready" not in page_md
        if pg == "Executive Overview":
            assert "Executive Overview" in page_md
            assert "Omnichannel operational health" not in page_md
            assert '<div class="vos-page-desc">' not in page_md
            assert "\n\n" not in next(m.value for m in at.markdown if '<div class="vos-top-header">' in m.value)

    # Log out cleanly returns to Login card
    at.sidebar.button(key="vos_logout_btn").click().run()
    assert not at.exception
    assert "authenticated" not in at.session_state
    assert len(at.button) >= 1 and any(b.key == "vos_login_submit" for b in at.button)
