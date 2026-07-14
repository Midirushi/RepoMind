import argparse

def main():
    parser = argparse.ArgumentParser(description="RepoMind UI Launcher")
    parser.add_argument(
        "--mode",
        choices=["cli", "tui", "web"],
        default="cli",
        help="UI mode: cli (default), tui, web"
    )
    args = parser.parse_args()
    
    if args.mode == "tui":
        from agent.ui.tui import run_tui
        run_tui()
    elif args.mode == "web":
        import uvicorn
        from agent.api.server import app
        uvicorn.run(app, host="0.0.0.0", port=8000)
    else:
        from agent.main import main as cli_main
        cli_main()

if __name__ == "__main__":
    main()