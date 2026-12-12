"""Contract tests for Farmer Profile API and responsive UI / localization features."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient


def test_ui_farmer_profile_localization_and_no_iot_contracts(tmp_path, monkeypatch):
    from config import settings as cfg_mod

    monkeypatch.setattr(cfg_mod, "BASE_DIR", tmp_path)
    monkeypatch.setattr(cfg_mod, "save_env_key", lambda *a, **kw: tmp_path / ".env")
    from api.app import create_app

    local_app = create_app()
    client = TestClient(local_app)

    r_post = client.post(
        "/api/profile",
        json={
            "farmer_name": "Srinivas",
            "village_city": "Tenali",
            "land_acres": 3.5,
            "primary_crop": "Paddy(Common)",
            "is_tenant_farmer": True,
            "has_irrigation_source": True,
        },
    )
    assert r_post.status_code == 200
    r_get = client.get("/api/profile")
    assert r_get.status_code == 200
    assert r_get.json()["profile"]["farmer_name"] == "Srinivas"

    ui_html = (Path(__file__).resolve().parent.parent / "ui" / "index.html").read_text(encoding="utf-8")

    # Core voice, FAQ, audio, and scheme interview UI contracts
    assert "stopAllAudio" in ui_html
    assert "I18N" in ui_html
    assert "openModeChat" in ui_html
    assert "/api/config/keys" not in ui_html
    assert "cfgGroq" not in ui_html
    assert "schAcres" not in ui_html
    assert "profAcres" not in ui_html
    assert 'onclick="sendQuery(' not in ui_html
    assert 'addEventListener("click", () => sendQuery(item.q))' in ui_html
    assert "dismissFaqSection" in ui_html
    assert "restoreFaqSection" in ui_html
    assert "vpSeek" in ui_html and "cycleAudioSpeed" in ui_html and "vpEq" in ui_html and "vpTime" in ui_html
    assert "overflow-wrap: anywhere" in ui_html and "word-break: break-word" in ui_html
    assert "msg-bot-text" in ui_html
    assert "pickRecorderOptions" in ui_html
    assert "mobileMicFallbackInput" in ui_html and 'capture="microphone"' in ui_html
    assert "window.isSecureContext" in ui_html and "uploadVoiceBlob" in ui_html
    assert "interviewSlotReplies" in ui_html and "interviewSlotHints" in ui_html
    assert "activeInterviewSlot" in ui_html and "resp.interview_slot" in ui_html

    # Confirm IoT UI & endpoints are completely removed and mobile responsiveness rules exist
    assert "/api/iot" not in ui_html
    assert "fieldLiveStrip" not in ui_html
    assert "controlPump" not in ui_html
    assert "mobile-mode-tabs" in ui_html
    assert ".table-wrap th, .table-wrap td" in ui_html
