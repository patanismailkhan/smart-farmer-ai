"""
Smart Farmer AI — Unified Application Entry Point (Member 1: Voice + AI Agent).

Modes:
  python main.py --mode web        (Default: Launches KisaanMitra Web Studio + FastAPI backend)
  python main.py --mode streamlit  (Launches unified Streamlit Voice + Mandi + Schemes App)
  python main.py --mode cli        (Interactive terminal mode with simultaneous text + spoken TTS)
  python main.py --mode mic        (Live push-to-talk microphone voice assistant loop)
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import ipaddress
import socket
import subprocess
import sys
import threading
from pathlib import Path

import uvicorn

from agent.llm_client import warmup_llm_models
from agent.main_agent import get_agent
from config.api_keys import get_active_llm_provider
from config.settings import get_settings
from voice.audio_utils import play_audio_file
from voice.speech_to_text import warmup_stt_model

# Ensure UTF-8 Telugu output prints cleanly on Windows terminals
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")


def _print_simultaneous_response(resp) -> None:
    print("\n" + "=" * 68)
    print(f"Farmer Query   : {resp.user_text}")
    print(f"Language       : {resp.language_label} ({resp.language_confidence:.0%}) | Intent: {resp.intent}")
    print(f"LLM Provider   : {resp.llm_provider} | Latency: {resp.latency_ms} ms")
    print("-" * 68)
    if resp.response_text_telugu:
        print(f"[తెలుగు / Telugu]  {resp.response_text_telugu}")
    if resp.response_text_english:
        print(f"[English]          {resp.response_text_english}")
    if resp.safety_warnings:
        for w in resp.safety_warnings:
            print(f"[SAFETY WARNING]   {w}")
    if resp.tool_calls:
        tools_summary = ", ".join(f"{t.tool_name}({t.source})" for t in resp.tool_calls)
        print(f"[Tools Executed]   {tools_summary}")
    if resp.audio_file_path:
        print(f"[Spoken Audio]     {resp.audio_file_path}")
    print("=" * 68 + "\n")


def run_cli_mode(speak_aloud: bool = True) -> None:
    agent = get_agent()
    settings = get_settings()
    print(
        f"\nSmart Farmer AI (CLI Mode) | Provider: {get_active_llm_provider()} | "
        f"Demo Fallback: {settings.allow_demo_fallback}"
    )
    print("Ask in English, Telugu, or Tanglish (type 'exit' to quit).\n")

    while True:
        try:
            query = input("Farmer > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting Smart Farmer AI.")
            break
        if not query or query.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break

        resp = agent.process_text(text=query, session_id="cli_session", include_audio=True)
        _print_simultaneous_response(resp)
        if speak_aloud and resp.audio_file_path:
            play_audio_file(Path(resp.audio_file_path))


def run_mic_mode() -> None:
    agent = get_agent()
    print("\nSmart Farmer AI (Live Microphone Mode)")
    print("Press ENTER to speak (smart silence detection), or type 'q' to quit.\n")

    while True:
        try:
            cmd = input("Press [Enter] to record voice (or 'q' to quit) > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if cmd.lower() in {"q", "quit", "exit"}:
            break

        print("Listening... speak now.")
        resp = agent.process_microphone(session_id="mic_session", play_response=True)
        _print_simultaneous_response(resp)


def _is_port_available(host: str, port: int) -> bool:
    """Return True if host:port can be exclusively bound without conflict."""
    probe_host = "127.0.0.1" if host in {"0.0.0.0", "::", ""} else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.25)
        if probe.connect_ex((probe_host, port)) == 0:
            return False

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


def resolve_available_port(host: str, preferred_port: int, allow_auto_fallback: bool = True) -> int:
    """Use preferred_port if free; otherwise scan forward when auto-fallback is allowed."""
    if _is_port_available(host, preferred_port):
        return preferred_port

    if not allow_auto_fallback:
        raise RuntimeError(
            f"Port {preferred_port} is already in use on {host}. "
            f"Try passing a different port, e.g. --port {preferred_port + 1}."
        )

    for candidate in range(preferred_port + 1, preferred_port + 25):
        if _is_port_available(host, candidate):
            print(
                f"Notice: Port {preferred_port} is already in use. "
                f"Automatically switching to free port {candidate}."
            )
            return candidate

    raise RuntimeError(f"No free ports found in range {preferred_port}-{preferred_port + 24}.")


def run_streamlit_mode(host: str, port: int, allow_auto_fallback: bool = True, script_name: str = "streamlit_app.py") -> None:
    chosen_port = resolve_available_port(host, port, allow_auto_fallback=allow_auto_fallback)
    app_path = Path(__file__).resolve().parent / script_name
    print(f"\nStarting Smart Farmer AI ({script_name}) at http://{host}:{chosen_port}")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(app_path),
            "--server.address",
            host,
            "--server.port",
            str(chosen_port),
        ],
        check=False,
    )


def _get_local_lan_ip() -> str:
    """Return this machine's active LAN IPv4 address for mobile device testing, or '127.0.0.1'."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.settimeout(0.2)
            s.connect(("10.255.255.255", 1))
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127."):
                return ip
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith("127."):
                return ip
    except OSError:
        pass
    return "127.0.0.1"


def ensure_dev_ssl_cert(cert_dir: Path | None = None) -> tuple[Path, Path]:
    """
    Generate or reuse a local self-signed TLS certificate (covering localhost, 127.0.0.1,
    and current LAN IP) so mobile browsers allow live microphone access over Wi-Fi.
    """
    target_dir = Path(cert_dir) if cert_dir else (Path(__file__).resolve().parent / "certs")
    target_dir.mkdir(parents=True, exist_ok=True)
    cert_file = target_dir / "dev_cert.pem"
    key_file = target_dir / "dev_key.pem"
    ip_marker = target_dir / "lan_ip.txt"
    lan_ip = _get_local_lan_ip()

    if cert_file.exists() and key_file.exists() and ip_marker.exists():
        if ip_marker.read_text(encoding="utf-8").strip() == lan_ip:
            return cert_file, key_file

    from cryptography import x509  # type: ignore
    from cryptography.hazmat.primitives import hashes, serialization  # type: ignore
    from cryptography.hazmat.primitives.asymmetric import rsa  # type: ignore
    from cryptography.x509.oid import NameOID  # type: ignore

    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    now = dt.datetime.now(dt.timezone.utc)
    subject = issuer = x509.Name(
        [
            x509.NameAttribute(NameOID.COMMON_NAME, "Smart Farmer AI Local Dev"),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Smart Farmer AI"),
        ]
    )

    san_entries: list[x509.GeneralName] = [
        x509.DNSName("localhost"),
        x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
    ]
    if lan_ip != "127.0.0.1":
        san_entries.append(x509.IPAddress(ipaddress.ip_address(lan_ip)))

    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(private_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(minutes=5))
        .not_valid_after(now + dt.timedelta(days=365))
        .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
        .sign(private_key, hashes.SHA256())
    )

    key_file.write_bytes(
        private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    cert_file.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    ip_marker.write_text(lan_ip, encoding="utf-8")
    return cert_file, key_file


def run_web_mode(
    host: str,
    port: int,
    allow_auto_fallback: bool = True,
    use_https: bool = False,
) -> None:
    chosen_port = resolve_available_port(host, port, allow_auto_fallback=allow_auto_fallback)
    threading.Thread(target=warmup_stt_model, daemon=True).start()
    threading.Thread(target=warmup_llm_models, daemon=True).start()

    lan_ip = _get_local_lan_ip()
    if use_https:
        cert_file, key_file = ensure_dev_ssl_cert()
        print(f"\nStarting Smart Farmer AI Voice & Text Studio (HTTPS Enabled)")
        print(f"  Desktop URL : https://127.0.0.1:{chosen_port}")
        if host == "0.0.0.0" or lan_ip != "127.0.0.1":
            print(f"  Mobile URL  : https://{lan_ip}:{chosen_port}")
            print("  (On mobile: tap Advanced -> Proceed once for live microphone access)\n")
        uvicorn.run(
            "api.app:app",
            host=host,
            port=chosen_port,
            reload=False,
            ssl_certfile=str(cert_file),
            ssl_keyfile=str(key_file),
        )
        return

    print(f"\nStarting Smart Farmer AI Voice & Text Studio at http://{host}:{chosen_port}")
    if host == "0.0.0.0":
        print(
            f"Mobile Tip: Mobile browsers require HTTPS for live mic over Wi-Fi.\n"
            f"Run: python main.py --mode web --host 0.0.0.0 --https  ->  https://{lan_ip}:{chosen_port}\n"
        )
    uvicorn.run("api.app:app", host=host, port=chosen_port, reload=False)


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Smart Farmer AI (Member 1: Voice + AI Agent)")
    parser.add_argument(
        "--mode",
        choices=["web", "streamlit", "schemes", "cli", "mic"],
        default="web",
        help="Execution mode: KisaanMitra web UI (default), streamlit UI, schemes UI, cli, or mic",
    )
    parser.add_argument("--host", default=settings.api_host, help="API host for web/streamlit mode")
    parser.add_argument("--port", type=int, default=None, help="Port for web/streamlit mode")
    parser.add_argument(
        "--https",
        action="store_true",
        help="Serve web UI over HTTPS (required for live microphone on mobile over Wi-Fi LAN)",
    )
    parser.add_argument("--no-play", action="store_true", help="Disable speaker playback in CLI mode")
    args = parser.parse_args()

    if args.mode == "streamlit":
        preferred_port = args.port if args.port is not None else 8501
        run_streamlit_mode(args.host, preferred_port, allow_auto_fallback=(args.port is None), script_name="streamlit_app.py")
    elif args.mode == "schemes":
        preferred_port = args.port if args.port is not None else 8502
        run_streamlit_mode(args.host, preferred_port, allow_auto_fallback=(args.port is None), script_name="schemes_app.py")
    elif args.mode == "web":
        preferred_port = args.port if args.port is not None else settings.api_port
        run_web_mode(
            args.host,
            preferred_port,
            allow_auto_fallback=(args.port is None),
            use_https=args.https,
        )
    elif args.mode == "cli":
        run_cli_mode(speak_aloud=not args.no_play)
    elif args.mode == "mic":
        run_mic_mode()


if __name__ == "__main__":
    main()
