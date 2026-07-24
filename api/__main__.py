from __future__ import annotations

import argparse

import uvicorn

from api.config import load_api_settings, load_or_create_api_key


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Alfred Local API")
    parser.add_argument(
        "--show-key",
        action="store_true",
        help="Mostra a chave da API e encerra.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    settings = load_api_settings()
    key = load_or_create_api_key(settings)

    if args.show_key:
        print(key)
        return 0

    print(f"Alfred API: http://{settings.host}:{settings.port}")
    if settings.docs_enabled:
        print(f"Documentação: http://{settings.host}:{settings.port}/docs")
    print(f"Chave armazenada em: {settings.api_key_path}")

    uvicorn.run(
        "api.app:app",
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level,
        reload=False,
        workers=1,
        proxy_headers=False,
        access_log=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
