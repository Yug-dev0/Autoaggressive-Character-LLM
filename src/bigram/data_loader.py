import pathlib


def load_names(file_path):
    """Load non-empty stripped names from a UTF-8 text file."""
    path = pathlib.Path(file_path)
    try:
        with path.open("r", encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]
    except FileNotFoundError:
        print(f"Error: Could not find file {file_path}")
        return []
