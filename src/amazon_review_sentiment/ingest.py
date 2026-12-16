from pathlib import Path

try:
    Path("data/samples/test").mkdir(
        parents=True,
        exist_ok=True,  # False
    )
except FileExistsError as e:
    # Runs if the directory already exists AND exist_ok=False (stores error details in 'e')
    print(f"Folder already exists: {e}")
