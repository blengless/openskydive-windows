"""Command line entry point for OpenSkydive."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import webbrowser
from pathlib import Path
from typing import Any

from . import __version__
from .backends import create_runtime, runtime_capabilities
from .backends.base import close_runtime
from .config import DIRECT_PROVIDERS, PROVIDER_DEFAULTS, Settings, db_path, load_settings, save_settings
from .store import Store


def _add_common_provider_args(p: argparse.ArgumentParser, *, gateway: bool = False) -> None:
    choices = tuple(PROVIDER_DEFAULTS) if gateway else DIRECT_PROVIDERS
    p.add_argument("--provider", choices=choices, help="Model provider (Codex CLI is direct only, local GPU models require a gateway)")
    p.add_argument("--model", help="Model name (overrides saved settings for this run)")
    p.add_argument("--base-url", help="Provider base URL (OpenAI-compatible servers, proxies...)")
    p.add_argument("--api-key", help="Provider API key override for this run (prefer env vars)")
    p.add_argument("--api-key-env", help="Read a key from this variable, including for custom endpoints")
    p.add_argument("--policy", choices=["strict", "balanced", "permissive", "guide"], help="Safety confirmation policy")
    p.add_argument("--fps", type=int, help="Screen stream frames per second (1-30)")


def _apply_overrides(settings: Settings, args: argparse.Namespace) -> None:
    options = ("provider", "model", "base_url", "api_key", "api_key_env", "policy", "fps", "l2_base_url", "codex_fast")
    patch = {k: getattr(args, k) for k in options if getattr(args, k, None) is not None}
    # An explicit direct endpoint wins over a previously saved gateway.
    if any(k in patch for k in ("provider", "base_url")) and not getattr(args, "gateway_url", None):
        patch["gateway_url"] = ""
    settings.update(patch)


def _add_browser_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--browser", metavar="URL", help="Control an isolated browser page via screenshots and input")
    p.add_argument("--viewport", default="1280x800", metavar="WIDTHxHEIGHT", help="Isolated browser size")


async def _runtime_for(args: argparse.Namespace, settings: Settings, mode: str):
    if getattr(args, "codex_fast", False) and (args.demo or not settings.codex_fast):
        raise ValueError("--codex-fast requires the direct Codex CLI provider. Use --provider codex without a gateway.")
    if not settings.gateway_url and settings.provider not in DIRECT_PROVIDERS:
        raise ValueError(f"{settings.provider} requires 'openskydive gateway' and a client --gateway-url")
    if getattr(args, "virtual", False):
        if args.demo or getattr(args, "browser", None):
            raise ValueError("--virtual is a separate capture target from --browser and --demo")
        if settings.provider == "mock" and not settings.gateway_url:
            raise ValueError("Use --demo for the scripted model. --virtual needs a vision provider or gateway.")
        return create_runtime("virtual")
    if getattr(args, "browser", None) is None:
        return create_runtime(mode)
    if args.demo or (settings.provider == "mock" and not settings.gateway_url):
        raise ValueError("Choose a vision model or a gateway for --browser. The scripted demo is virtual only.")
    from .backends.browser import BrowserRuntime, viewport

    return await BrowserRuntime(args.browser, viewport(args.viewport)).start()


def _client_overrides(args: argparse.Namespace, settings: Settings) -> None:
    if args.demo:
        if getattr(args, "vision_only", False):
            raise ValueError("Use --virtual --vision-only to test a real model on the simulated desktop.")
        settings.vision_only = False
        settings.gateway_url = ""
        settings.gateway_token = ""
        settings.l2_base_url = ""
        settings.grounder_base_url = ""
        return
    if getattr(args, "vision_only", False):
        settings.vision_only = True
    gateway = getattr(args, "gateway_url", None)
    if gateway:
        settings.gateway_url = gateway
        settings.gateway_token = os.environ.get("OPENSKYDIVE_GATEWAY_TOKEN", "")
    if getattr(args, "realtime", False):
        settings.realtime = True
        settings.temporal_context = True
    if getattr(args, "max_steps", None) is not None:
        if not 1 <= args.max_steps <= 200:
            raise ValueError("--max-steps must be between 1 and 200")
        settings.max_steps = args.max_steps
    settings.normalize()
    if gateway and not settings.gateway_url:
        raise ValueError("Invalid gateway URL")


def _add_control_args(p: argparse.ArgumentParser) -> None:
    _add_browser_args(p)
    p.add_argument(
        "--codex-fast", action=argparse.BooleanOptionalAction, default=None,
        help="Request Fast with direct Codex CLI (defaults to gpt-6.3-astra, typically 2x Standard usage on ChatGPT)",
    )
    p.add_argument("--virtual", action="store_true", help="Run the selected model on the isolated simulated desktop")
    p.add_argument("--vision-only", action="store_true", help="Plan from pixels without shortcuts, UI labels or open_app")


def _add_client_args(p: argparse.ArgumentParser) -> None:
    _add_control_args(p)
    p.add_argument("--gateway-url", help="Inference gateway. Token via OPENSKYDIVE_GATEWAY_TOKEN")
    p.add_argument("--realtime", action="store_true", help="Enable continuous observation with a realtime gateway")
    p.add_argument("--max-steps", type=int, help="Task step budget (1–200)")


async def _run_server(args: argparse.Namespace) -> int:
    from aiohttp import web

    from .server import create_app

    settings = load_settings()
    demo = bool(getattr(args, "demo", False))
    if demo:
        settings.provider = "mock"
        settings.cursor_speed = 0
        settings.step_delay_ms = 120
    _apply_overrides(settings, args)
    if getattr(args, "l2_model", None):
        settings.l2_model = args.l2_model.strip()
    if getattr(args, "l2_format", None):
        settings.l2_format = args.l2_format.strip()
    if getattr(args, "l2_compact_thought", False):
        settings.l2_compact_thought = True
    settings.normalize()
    if args.demo:
        settings.provider = "mock"
    mode = "virtual" if (demo or settings.provider == "mock") else "real"
    try:
        _client_overrides(args, settings)
        runtime = await _runtime_for(args, settings, mode)
        mode = runtime.mode
    except Exception as exc:  # noqa: BLE001
        print(f"error: could not initialize the {mode} desktop runtime: {exc}", file=sys.stderr)
        if mode == "real" and not getattr(args, "browser", None):
            print("tip: run `openskydive demo` to try OpenSkydive on the virtual demo desktop.", file=sys.stderr)
        return 2
    store = Store(db_path())
    store.mark_stale_running()
    app = create_app(settings, runtime=runtime, store=store, persist_settings=not demo)
    host = args.host
    port = args.port
    shown_host = "127.0.0.1" if host in {"0.0.0.0", "::", ""} else host
    if ":" in shown_host and not shown_host.startswith("["):
        shown_host = f"[{shown_host}]"
    url = f"http://{shown_host}:{port}"
    loopback = host in {"127.0.0.1", "localhost", "::1"}
    if not loopback:
        print(
            f"warning: binding to {host} exposes unauthenticated desktop control to other machines on the network.",
            file=sys.stderr,
        )
    print(
        "\n".join(
            [
                "",
                f"  OpenSkydive {__version__}",
                f"  console : {url}",
                f"  desktop : {mode}" + (" (virtual demo desktop)" if mode == "virtual" else " (isolated page)" if mode == "browser" else " (live screen)"),
                f"  provider: {settings.provider} · {settings.effective_model}",
                f"  safety  : {settings.policy} policy · monitor={settings.monitor}",
                "",
                "  Stop a task with the Stop button, Esc twice, or moving the mouse (real desktop).",
                "  Press Ctrl+C to quit.",
                "",
            ]
        )
    )
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, host, port)
    try:
        await site.start()
    except OSError as exc:
        print(f"error: could not bind {host}:{port}: {exc}", file=sys.stderr)
        await runner.cleanup()
        return 2
    if not args.no_open and os.environ.get("OPENSKYDIVE_NO_BROWSER") != "1":
        try:
            webbrowser.open(url)
        except Exception:  # noqa: BLE001
            pass
    try:
        await asyncio.Event().wait()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        await runner.cleanup()
    return 0


async def _run_headless(args: argparse.Namespace) -> int:
    from .agent import AgentEngine
    from .providers.factory import create_provider

    settings = load_settings()
    if args.demo:
        settings.provider = "mock"
        settings.cursor_speed = 0
    _apply_overrides(settings, args)
    if getattr(args, "l2_model", None):
        settings.l2_model = args.l2_model.strip()
    if getattr(args, "l2_format", None):
        settings.l2_format = args.l2_format.strip()
    if getattr(args, "l2_compact_thought", False):
        settings.l2_compact_thought = True
    settings.normalize()
    if settings.provider == "mock":
        settings.cursor_speed = 0
    mode = "virtual" if (args.demo or settings.provider == "mock") else "real"
    try:
        _client_overrides(args, settings)
        runtime = await _runtime_for(args, settings, mode)
        mode = runtime.mode
    except Exception as exc:  # noqa: BLE001
        print(f"error: could not initialize the {mode} desktop runtime: {exc}", file=sys.stderr)
        return 2
    store = Store(db_path())
    settings.step_delay_ms = min(settings.step_delay_ms, 50)

    seen: list[dict[str, Any]] = []
    interactive = sys.stdin.isatty() and not args.yes and not args.json

    async def on_event(event: dict[str, Any]) -> None:
        seen.append(event)
        etype = event["type"]
        data = event["data"]
        if args.json:
            return
        if etype == "thought":
            print(f"  · {data.get('text', '')}")
        elif etype == "message":
            print(f"  💬 {data.get('text', '')}")
        elif etype == "action":
            mark = "✓" if data.get("ok") else "✗"
            print(f"  {mark} [{data.get('step')}] {data.get('describe')} — {data.get('detail', '')}")
        elif etype == "confirm_request":
            print(f"\n  ⚠ approval needed: {data.get('describe')}\n    reason: {data.get('reason')}")
        elif etype == "done":
            print(f"  ✅ done: {data.get('text', '')}")
        elif etype == "stopped":
            print(f"  ■ stopped ({data.get('reason')})")
        elif etype == "error":
            print(f"  ! error: {data.get('message')}" + (f" ({data.get('hint')})" if data.get("hint") else ""))
        elif etype == "ask":
            print(f"  ❓ {data.get('text', '')}")

    engine = AgentEngine(settings, runtime, store, broadcaster=on_event)

    # Approval handling: interactive prompt via a background task watching events.
    async def approval_watcher() -> None:
        handled: set[str] = set()
        while True:
            await asyncio.sleep(0.05)
            for ev in list(seen):
                if ev["type"] != "confirm_request":
                    continue
                rid = ev["data"].get("request_id", "")
                if rid in handled:
                    continue
                handled.add(rid)
                if args.yes:
                    approved = True
                elif interactive and not args.json:
                    prompt = f"  Approve this action? [y/N] "
                    try:
                        answer = await asyncio.to_thread(input, prompt)
                    except EOFError:
                        answer = ""
                    approved = answer.strip().lower() in {"y", "yes"}
                else:
                    approved = False
                engine.resolve_confirmation(approved, rid)

    watcher = asyncio.create_task(approval_watcher())
    try:
        try:
            result = await engine.run_task(args.task)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    finally:
        if watcher:
            watcher.cancel()
            try:
                await watcher
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        try:
            await engine.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            await close_runtime(runtime)
        except Exception:  # noqa: BLE001
            pass
        store.close()
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"\n  session {result['session_id']}: {result['status']} · {result['steps']} steps · {result['input_tokens']}+{result['output_tokens']} tokens")
    return 0 if result["status"] == "done" else 1


def _cmd_doctor(args: argparse.Namespace) -> int:
    settings = load_settings()
    caps = runtime_capabilities("virtual" if args.demo else "real")
    print(f"OpenSkydive {__version__} · Python {caps['python']} · {caps['platform']}")
    print("\nRuntime:")
    real = caps.get("real_desktop", {})
    if args.demo:
        print("  virtual demo desktop: available (run `openskydive demo`)")
    else:
        print(f"  real desktop available : {real.get('available')}")
        print(f"  screen capture         : {real.get('capture')}")
        print(f"  input injection        : {real.get('input')}")
        print(f"  overlay                : {real.get('overlay')}")
        for note in real.get("notes", []):
            print(f"  note                   : {note}")
    print("\nModel provider:")
    print(f"  provider        : {settings.provider} ({settings.defaults.get('label', '')})")
    print(f"  model           : {settings.effective_model}")
    print(f"  base url        : {settings.effective_base_url or '(none)'}")
    if settings.provider == "codex":
        print("  account         : check with `codex login status`")
        print(f"  request Fast    : {settings.codex_fast}")
    else:
        env = settings.effective_api_key_env
        key_ok = bool(settings.effective_api_key)
        print(f"  api key         : {'configured' if key_ok else 'MISSING'}" + (f" (from env {env})" if env and os.environ.get(env) else ""))
        if not key_ok and settings.provider != "mock":
            print(f"  hint            : export {env or 'OPENAI_API_KEY'}=... or paste a key in the web console Settings")
    print("\nSafety:")
    print(f"  policy          : {settings.policy}")
    print(f"  reasoning monitor: {settings.monitor}")
    print("\nStorage:")
    print(f"  data directory  : {Path(db_path()).parent}")
    print(f"  database        : {db_path()}")
    print("\nDemo (no API key needed): openskydive demo")
    return 0


async def _run_bench(args: argparse.Namespace) -> int:
    from .bench import format_summary, run_benchmark

    settings = Settings(provider="mock", step_delay_ms=0, cursor_speed=0)
    if args.provider and args.provider != "mock":
        settings = load_settings()
        settings.provider = args.provider
        if args.model:
            settings.model = args.model
        if args.base_url:
            settings.base_url = args.base_url
        settings.step_delay_ms = 0
        settings.cursor_speed = 0
        settings.normalize()
    summary = await run_benchmark(repeat=args.repeat, settings=settings)
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(format_summary(summary))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        if not args.json:
            print(f"\nwritten to {out}")
    return 0 if summary["successes"] == summary["runs"] else 1


def _connectable_host(host: str) -> str:
    h = (host or "127.0.0.1").strip()
    if h in {"", "0.0.0.0"}:
        return "127.0.0.1"
    if h == "::":
        return "[::1]"
    if ":" in h and not h.startswith("["):
        return f"[{h}]"
    return h


async def _run_gateway(args: argparse.Namespace) -> int:
    from aiohttp import web
    from .gateway import build_default_registry, create_gateway_app
    from .gateway.stt import GatewaySTT

    settings = load_settings()
    if args.demo and not getattr(args, "provider", None):
        settings.provider = "mock"
    _apply_overrides(settings, args)
    if settings.provider == "codex":
        print("Codex CLI is direct only. Start a client with --provider codex or choose a different gateway provider.", file=sys.stderr)
        return 2
    if getattr(args, "l2_model", None):
        settings.l2_model = args.l2_model.strip()
    if getattr(args, "l2_format", None):
        settings.l2_format = args.l2_format.strip()
    if getattr(args, "l2_compact_thought", False):
        settings.l2_compact_thought = True
    settings.normalize()
    if getattr(args, "adapter", None) is not None:
        os.environ["OPENSKYDIVE_OMNI_ADAPTER"] = args.adapter.strip()
    if getattr(args, "no_4bit", False):
        os.environ["OPENSKYDIVE_OMNI_4BIT"] = "0"
    if getattr(args, "compact", False):
        os.environ["OPENSKYDIVE_OMNI_COMPACT"] = "1"
    if settings.provider == "qwen-stream":
        if not settings.effective_model:
            print("error: supply --model with a local Qwen3.5 checkpoint directory", file=sys.stderr)
            return 2
        for name, attr in (("PIXELS", "image_max_pixels"), ("KV_MODE", "kv_mode"), ("ACTIONS", "allowed_actions")):
            value = getattr(args, attr, None)
            if value is not None:
                os.environ["OPENSKYDIVE_QWEN_" + name] = str(value)
    elif getattr(args, "allowed_actions", None):
        print("error: --allowed-actions only applies to --provider qwen-stream", file=sys.stderr)
        return 2
    if getattr(args, "image_max_pixels", None):
        os.environ["OPENSKYDIVE_OMNI_MAX_PIXELS"] = str(args.image_max_pixels)
    if getattr(args, "kv_mode", None):
        os.environ["OPENSKYDIVE_OMNI_KV_MODE"] = args.kv_mode
        if args.kv_mode in {"auto", "stateful", "single"}:
            os.environ["OPENSKYDIVE_SGLANG_KV_MODE"] = args.kv_mode
        elif args.kv_mode in {"prefix", "stateless"}:
            os.environ["OPENSKYDIVE_SGLANG_KV_MODE"] = "single"
    if getattr(args, "max_kv_turns", None):
        os.environ["OPENSKYDIVE_OMNI_MAX_KV_TURNS"] = str(args.max_kv_turns)
        os.environ["OPENSKYDIVE_SGLANG_MAX_TURNS"] = str(args.max_kv_turns)
    if getattr(args, "swa_window", None):
        os.environ["OPENSKYDIVE_OMNI_SWA_WINDOW"] = str(args.swa_window)
    if getattr(args, "sglang_format", None):
        os.environ["OPENSKYDIVE_SGLANG_FORMAT"] = args.sglang_format
    if getattr(args, "sglang_constrained", False):
        os.environ["OPENSKYDIVE_SGLANG_CONSTRAINED"] = "1"
    if getattr(args, "sglang_coord_space", None):
        os.environ["OPENSKYDIVE_SGLANG_COORD_SPACE"] = args.sglang_coord_space
    if getattr(args, "sglang_max_tokens", None):
        os.environ["OPENSKYDIVE_SGLANG_MAX_TOKENS"] = str(args.sglang_max_tokens)

    try:
        registry = build_default_registry(settings)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if getattr(args, "preload", False):
        for adapter in registry.adapters:
            loader = getattr(adapter, "preload", None)
            if callable(loader):
                print(f"Preloading adapter '{adapter.route}' onto GPU...", flush=True)
                await asyncio.to_thread(loader)

    raw_token = (getattr(args, "token", None) or os.environ.get("OPENSKYDIVE_GATEWAY_TOKEN") or "").strip()
    tokens = {raw_token} if raw_token else set()
    stt_backend = "off" if getattr(args, "no_stt", False) else (
        getattr(args, "stt_backend", None) or os.environ.get("OPENSKYDIVE_GATEWAY_STT_BACKEND") or "auto"
    )
    stt = GatewaySTT(
        backend=stt_backend,
        model=(getattr(args, "stt_model", None) or os.environ.get("OPENSKYDIVE_GATEWAY_STT_MODEL") or "small"),
        device=(getattr(args, "stt_device", None) or os.environ.get("OPENSKYDIVE_GATEWAY_STT_DEVICE") or "cpu"),
        base_url=(getattr(args, "stt_base_url", None) or os.environ.get("OPENSKYDIVE_GATEWAY_STT_URL") or ""),
        api_key=(getattr(args, "stt_api_key", None) or os.environ.get("OPENSKYDIVE_GATEWAY_STT_KEY") or ""),
    )
    if getattr(args, "preload", False) and stt.mode in {"sensevoice", "paraformer", "local"}:
        print(f"Preloading gateway STT ({stt.backend_name})...", flush=True)
        await asyncio.to_thread(stt.preload)
    app = create_gateway_app(settings, registry=registry, auth_tokens=tokens, stt=stt)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, args.host, args.port)
    await site.start()
    ws_url = f"ws://{_connectable_host(args.host)}:{args.port}/gateway/v1/ws"
    print(f"OpenSkydive Gateway {__version__} listening on {ws_url}")
    print(f"  backend route   : {settings.provider} ({settings.effective_model})")
    if settings.provider == "qwen-stream":
        adapter = registry.adapters[0]
        print(f"  visual stream   : {adapter.pixels} pixels, cache={adapter.kv_mode}")
        print(f"  action set      : {', '.join(adapter.words)}")
    elif settings.provider == "local-omni":
        adapter = registry.adapters[0]
        runtime = adapter._runtime
        label = "v4-1080 (merged)" if adapter.v4_export else runtime.adapter_id or "none"
        print(f"  omni adapter    : {label} ({'compact' if runtime.compact else 'json'})")
        print(f"  4-bit NF4       : {runtime.load_in_4bit}")
        print(f"  kv cache        : {runtime.kv_mode} (max_turns={runtime.max_kv_turns})")
    elif settings.provider == "sglang":
        print(f"  sglang url      : {settings.effective_base_url}")
        print(
            f"  sglang mode     : format={os.environ.get('OPENSKYDIVE_SGLANG_FORMAT', 'compact')}, "
            f"kv={os.environ.get('OPENSKYDIVE_SGLANG_KV_MODE', 'auto')} "
            f"(max_turns={os.environ.get('OPENSKYDIVE_SGLANG_MAX_TURNS', '4')}), "
            f"constrained={os.environ.get('OPENSKYDIVE_SGLANG_CONSTRAINED', '0') == '1'}, "
            f"coord_space={os.environ.get('OPENSKYDIVE_SGLANG_COORD_SPACE', 'auto')}, "
            f"json_max_tokens={os.environ.get('OPENSKYDIVE_SGLANG_MAX_TOKENS', '128')}"
        )
    if settings.l2_base_url:
        print(
            f"  vllm l2 url     : {settings.l2_base_url} "
            f"(model={settings.l2_model or 'local-omni'}, format={settings.l2_format}, audio=native)"
        )
    print(f"  stt             : {stt.backend_name}")
    print(f"  auth            : {'Bearer token required' if tokens else 'open (local dev)'}")
    print("  press Ctrl+C to stop")
    try:
        await asyncio.Event().wait()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        await runner.cleanup()
    return 0


async def _run_daemon(args: argparse.Namespace) -> int:
    from aiohttp import web
    from .server import create_app

    settings = Settings() if args.demo else load_settings()
    if args.demo and not getattr(args, "provider", None):
        settings.provider = "mock"
    if args.demo:
        settings.cursor_speed = 0
    _apply_overrides(settings, args)
    if getattr(args, "l2_model", None):
        settings.l2_model = args.l2_model.strip()
    if getattr(args, "l2_format", None):
        settings.l2_format = args.l2_format.strip()
    if getattr(args, "l2_compact_thought", False):
        settings.l2_compact_thought = True
    settings.normalize()

    embedded = bool(getattr(args, "embedded_gateway", False))
    if embedded and settings.provider == "codex":
        print("Codex CLI is direct only. Omit --embedded-gateway.", file=sys.stderr)
        return 2
    env_gateway = "" if args.provider == "codex" else os.environ.get("OPENSKYDIVE_GATEWAY_URL")
    gw_url = (getattr(args, "gateway_url", "") or env_gateway or "").strip()
    if not gw_url and embedded:
        gw_url = f"ws://{_connectable_host(args.host)}:{args.port}/gateway/v1/ws"
    if gw_url:
        settings.update({"gateway_url": gw_url})
    elif args.demo:
        # In --demo without explicit gateway flags, do not inherit a stale persisted gateway_url.
        settings.gateway_url = ""
    gw_token = (getattr(args, "gateway_token", None) or os.environ.get("OPENSKYDIVE_GATEWAY_TOKEN") or "").strip()
    if gw_token:
        settings.gateway_token = gw_token
    if getattr(args, "profile", None):
        settings.gateway_profile = args.profile.strip()
    if getattr(args, "record", False):
        settings.record_trajectory = True
    if getattr(args, "realtime", False):
        settings.realtime = True
        settings.temporal_context = True

    if args.demo and args.vision_only:
        print("Use --virtual --vision-only with a vision model instead of --demo.", file=sys.stderr)
        return 2
    if args.demo:
        settings.vision_only = False
    elif args.vision_only:
        settings.vision_only = True
    mode = "virtual" if args.demo or args.virtual else "real"
    try:
        runtime = await _runtime_for(args, settings, mode)
    except Exception as exc:
        print(f"Cannot start runtime: {exc}", file=sys.stderr)
        return 2
    mode = runtime.mode
    store = Store(db_path())
    tokens = {settings.gateway_token} if embedded and settings.gateway_token else set()
    app = create_app(
        settings,
        runtime=runtime,
        store=store,
        persist_settings=not args.demo,
        embed_gateway=embedded,
        gateway_auth_tokens=tokens,
    )
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, args.host, args.port)
    await site.start()
    url = f"http://{args.host}:{args.port}"
    print(f"OpenSkydive Client Daemon {__version__} ({mode}) listening on {url}")
    print(f"  gateway_url     : {settings.gateway_url or '(direct local provider)'}")
    print(f"  embedded_gateway: {embedded}")
    print(f"  realtime_stream : {settings.realtime}")
    print(f"  auto_overlay    : {settings.auto_overlay}")
    print(f"  recording       : {settings.record_trajectory}")
    print("  press Ctrl+C to stop")
    try:
        await asyncio.Event().wait()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        await runner.cleanup()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="openskydive", description="Open-source real-time computer-use agent for your desktop.")
    parser.add_argument("--version", action="version", version=f"openskydive {__version__}")
    sub = parser.add_subparsers(dest="command")

    serve = sub.add_parser("serve", help="Run the local console against your real desktop (default)")
    serve.add_argument("--demo", action="store_true", help="Use the virtual demo desktop + scripted planner")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=9998)
    serve.add_argument("--no-open", action="store_true", help="Do not open the browser")
    _add_common_provider_args(serve)
    _add_client_args(serve)

    demo = sub.add_parser("demo", help="Run the virtual demo desktop (no screen permissions, no API key)")
    demo.add_argument("--host", default="127.0.0.1")
    demo.add_argument("--port", type=int, default=9998)
    demo.add_argument("--no-open", action="store_true")
    _add_common_provider_args(demo)

    run = sub.add_parser("run", help="Run one task headlessly and print the action log")
    run.add_argument("task")
    run.add_argument("--demo", action="store_true", help="Use the virtual demo desktop + scripted planner")
    run.add_argument("--yes", action="store_true", help="Auto-approve safety confirmations")
    run.add_argument("--json", action="store_true", help="Print the session result as JSON")
    _add_common_provider_args(run)
    _add_client_args(run)

    doctor = sub.add_parser("doctor", help="Check platform capabilities, permissions and provider config")
    doctor.add_argument("--demo", action="store_true")

    bench = sub.add_parser("bench", help="Run the virtual-desktop task benchmark and latency report")
    bench.add_argument("--repeat", type=int, default=1)
    bench.add_argument("--json", action="store_true")
    bench.add_argument("--out", help="Write the JSON report to this path")
    bench.add_argument("--provider", choices=["openai", "anthropic", "gemini", "mock"], help="Evaluate a real model provider instead of the scripted planner")
    bench.add_argument("--model")
    bench.add_argument("--base-url")

    gw = sub.add_parser("gateway", help="Run the standalone openskydive.gateway.v1 inference gateway")
    gw.add_argument("--demo", action="store_true", help="Serve the scripted mock adapter (no API key)")
    gw.add_argument("--host", default="127.0.0.1")
    gw.add_argument("--port", type=int, default=8780)
    gw.add_argument("--token", default="", help="Optional Bearer token required by clients")
    gw.add_argument("--adapter", default=None, help="HF repo or local path for LoRA adapter (used with --provider local-omni)")
    gw.add_argument("--no-4bit", action="store_true", help="Disable 4-bit NF4 quantization for --provider local-omni")
    gw.add_argument("--compact", action="store_true", help="Force compact DSL output mode for --provider local-omni")
    gw.add_argument("--allowed-actions", help="Limit qwen-stream commands, e.g. Left,Right,Up,Down,Tab,Enter")
    gw.add_argument("--image-max-pixels", type=int, default=None, help="Max vision encoder pixels (default 2359296 = 1080P working frame)")
    gw.add_argument(
        "--kv-mode",
        choices=["auto", "stateful", "prefix", "single", "stateless"],
        default=None,
        help="KV mode for local-omni, sglang or qwen-stream (auto, prefix, stateful, stateless)",
    )
    gw.add_argument("--max-kv-turns", type=int, default=None, help="Max visual turns in session KV/Radix before rebase (default 4)")
    gw.add_argument("--swa-window", type=int, default=None, help="Optional hybrid sliding-window attention size for local-omni")
    gw.add_argument("--sglang-format", choices=["compact", "json", "ui-tars"], default=None, help="Output format for --provider sglang (default: compact)")
    gw.add_argument("--sglang-constrained", action="store_true", help="Enable XGrammar regex/json_schema constrained decoding for --provider sglang")
    gw.add_argument(
        "--sglang-coord-space",
        choices=["auto", "norm1000", "pixels"],
        default=None,
        help="Force SGLang coordinate contract (default: auto-detect; Qwen3-VL should be norm1000)",
    )
    gw.add_argument(
        "--sglang-max-tokens",
        type=int,
        default=None,
        help="Max output tokens for SGLang JSON actions (default: 128)",
    )
    gw.add_argument("--l2-base-url", default=None, help="Local vLLM/L2 OpenAI-compatible URL with native audio (e.g. http://127.0.0.1:8000/v1)")
    gw.add_argument("--l2-model", default=None, help="Model name served by --l2-base-url (default: local-omni)")
    gw.add_argument("--l2-format", choices=["compact", "json"], default=None, help="Output format for local vLLM L2 (default: compact)")
    gw.add_argument("--l2-compact-thought", action="store_true", help="Enable short 'think:' line in compact mode (Light CoT)")
    gw.add_argument(
        "--stt-backend",
        choices=["auto", "sensevoice", "paraformer", "sherpa", "whisper", "remote", "off"],
        default=None,
        help="Gateway STT backend (default: auto = SenseVoice-Small + Silero VAD if sherpa-onnx is installed)",
    )
    gw.add_argument("--stt-model", default=None, help="Gateway STT model (default: small for faster-whisper, or whisper-1 for remote)")
    gw.add_argument("--stt-device", default=None, help="Local faster-whisper device: cpu (default, 0 VRAM) or cuda")
    gw.add_argument("--stt-base-url", default=None, help="Optional remote OpenAI-compatible STT base URL for the gateway")
    gw.add_argument("--stt-api-key", default=None, help="Optional API key for --stt-base-url")
    gw.add_argument("--no-stt", action="store_true", help="Disable gateway-side /gateway/v1/audio/transcriptions")
    gw.add_argument("--preload", action="store_true", help="Load local model onto GPU at startup before accepting clients")
    _add_common_provider_args(gw, gateway=True)

    daemon = sub.add_parser("daemon", help="Run the decoupled desktop client daemon for the Electron HUD shell")
    daemon.add_argument("--demo", action="store_true", help="Run against the virtual demo desktop")
    daemon.add_argument("--host", default="127.0.0.1")
    daemon.add_argument("--port", type=int, default=9998)
    daemon.add_argument("--gateway-url", default="", help="Inference gateway WSS URL (e.g. ws://127.0.0.1:8780/gateway/v1/ws)")
    daemon.add_argument("--gateway-token", default="", help="Bearer token for the inference gateway")
    daemon.add_argument("--profile", default="auto", help="Opaque gateway routing profile")
    daemon.add_argument("--embedded-gateway", action="store_true", help="Mount a local /gateway/v1/ws on this same port for one-command demos")
    daemon.add_argument("--realtime", action="store_true", help="Enable continuous background frame streaming + realtime audio/interruption mode")
    daemon.add_argument("--record", action="store_true", help="Enable opt-in norm1000 trajectory recording")
    _add_common_provider_args(daemon, gateway=True)
    _add_control_args(daemon)

    version = sub.add_parser("version", help="Print version")
    version.set_defaults(command="version")
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")  # avoid crashes on legacy code pages (e.g. cp1252)
        except Exception:  # noqa: BLE001
            pass
    parser = build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if not raw_argv:
        raw_argv = ["serve"]
    elif raw_argv[0].startswith("-") and raw_argv[0] not in {"-h", "--help", "--version"}:
        # Allow `openskydive --port 9000` as shorthand for `openskydive serve --port 9000`.
        raw_argv = ["serve", *raw_argv]
    args = parser.parse_args(raw_argv)
    cmd = args.command
    if cmd == "version":
        print(f"openskydive {__version__}")
        return 0
    if cmd == "doctor":
        return _cmd_doctor(args)
    if cmd == "bench":
        return asyncio.run(_run_bench(args))
    if cmd == "run":
        try:
            return asyncio.run(_run_headless(args))
        except KeyboardInterrupt:
            return 130
    if cmd == "gateway":
        try:
            return asyncio.run(_run_gateway(args))
        except KeyboardInterrupt:
            return 130
    if cmd == "daemon":
        try:
            return asyncio.run(_run_daemon(args))
        except KeyboardInterrupt:
            return 130
    if cmd in {"serve", "demo"}:
        if cmd == "demo":
            args.demo = True
        try:
            return asyncio.run(_run_server(args))
        except KeyboardInterrupt:
            return 130
    parser.print_help()
    return 1
