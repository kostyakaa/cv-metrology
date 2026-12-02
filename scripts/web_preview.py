"""Optional browser preview adapter. Hardware stays disabled in this mode."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webapp.server import create_app
import uvicorn

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=3000)
    parser.add_argument('--strictPort', action='store_true')
    args = parser.parse_args()
    uvicorn.run(create_app(demo_only=True), host=args.host, port=args.port)
