#!/usr/bin/env python
"""Serve a LIBERO VFE progress predictor to the local RICL policy process."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vfe.progress_rpc import ProgressRpcServer
from vfe.runtime import LiberoVfeProgressPredictor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--device", default=None)
    parser.add_argument("--context-demo-index", type=int, default=0)
    parser.add_argument("--data-split-config", type=Path)
    parser.add_argument("--vfe-config", type=Path)
    args = parser.parse_args()
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        parser.error("The pickle-based VFE RPC service may only bind to a loopback address")

    predictor = LiberoVfeProgressPredictor(
        args.checkpoint,
        repo_root=ROOT,
        device=args.device,
        context_demo_index=args.context_demo_index,
        data_split_config=args.data_split_config,
        vfe_config=args.vfe_config,
    )
    server = ProgressRpcServer((args.host, args.port), predictor)
    logging.info("VFE progress server ready on %s:%d", args.host, args.port)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        predictor.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main()
