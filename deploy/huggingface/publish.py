"""Create or update the Hugging Face Space.

    pip install huggingface_hub
    hf auth login
    python deploy/huggingface/publish.py             # private Space called chat-with-database
    python deploy/huggingface/publish.py --public

It uses the free ZeroGPU hardware: up to 2 such Spaces per free account that is over 30 days old with a verified email.
"""
import argparse
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def assemble(target: Path) -> Path:
    """Collect exactly the files the Space needs. Local data, .env and tests are left out."""
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "2*_*.json", "2*_*.csv")
    for folder in ("app", "evaluation"):
        shutil.copytree(ROOT / folder, target / folder, ignore=ignore)
    shutil.rmtree(target / "app" / "ui")        # the Streamlit pages
    for name in ("space.py", "requirements.txt", "README.md"):
        shutil.copy(HERE / name, target)
    return target


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", nargs="?", default="chat-with-database", help="Space name, or owner/name")
    ap.add_argument("--public", action="store_true", help="let anyone open a newly created Space")
    ap.add_argument("--files-only", metavar="FOLDER", help="write the Space files to a new folder and stop")
    args = ap.parse_args()
    if args.files_only:
        folder = Path(args.files_only)
        folder.mkdir(parents=True)
        print("Files written to", assemble(folder))
        return
    from huggingface_hub import HfApi
    api = HfApi()
    repo = api.create_repo(args.name, repo_type="space", space_sdk="gradio", space_hardware="zero-a10g", private=not args.public, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        api.upload_folder(repo_id=repo.repo_id, repo_type="space", folder_path=assemble(Path(tmp)), commit_message="Update app", delete_patterns="*")
    print("Published:", repo)


if __name__ == "__main__":
    main()
