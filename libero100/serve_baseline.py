"""Serve the Table III plain pi0.5 policy from the pinned OpenPI environment."""
import argparse

from openpi.policies import policy_config
from openpi.serving import websocket_policy_server
from openpi.training import config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    policy = policy_config.create_trained_policy(
        config.get_config("pi05_libero100_seed123"), args.checkpoint_dir
    )
    websocket_policy_server.WebsocketPolicyServer(
        policy=policy, host="127.0.0.1", port=args.port, metadata=policy.metadata
    ).serve_forever()


if __name__ == "__main__":
    main()
