"""musicfind: search a music library by description or by example song.

Usage:
    python musicfind.py index ~/Music
    python musicfind.py search "rainy day, mellow acoustic"
    python musicfind.py like some_song.mp3
"""
from pathlib import Path

import numpy as np
import typer

app = typer.Typer(help="Search your music library by sound.", no_args_is_help=True)

MODEL_NAME = "laion/clap-htsat-unfused"  # pretrained CLAP checkpoint (general audio, includes music)
SAMPLE_RATE = 48000                     # CLAP expects 48 kHz mono
WINDOW = 10 * SAMPLE_RATE               # CLAP takes ~10 seconds at a time
MAX_WINDOWS = 6                         # windows sampled per song (evenly spaced)
AUDIO_EXTS = {".mp3", ".wav", ".flac", ".m4a", ".ogg"}
INDEX_FILE = Path("musicfind_index.npz")

_model_cache = None


# ---------- model helpers ----------

def load_model():
    """Load CLAP once and reuse it."""
    global _model_cache
    if _model_cache is None:
        from transformers import ClapModel, ClapProcessor

        typer.echo("Loading CLAP model (first run downloads it)...")
        model = ClapModel.from_pretrained(MODEL_NAME).eval()
        processor = ClapProcessor.from_pretrained(MODEL_NAME)
        _model_cache = (model, processor)
    return _model_cache


def as_tensor(output):
    """Different transformers versions return a tensor or an output object."""
    import torch

    if isinstance(output, torch.Tensor):
        return output
    for attr in ("text_embeds", "audio_embeds", "pooler_output"):
        value = getattr(output, attr, None)
        if value is not None:
            return value
    raise RuntimeError("Could not read embeddings from the CLAP output.")


def normalize(vec: np.ndarray) -> np.ndarray:
    """Scale to length 1 so a dot product equals cosine similarity."""
    return vec / (np.linalg.norm(vec) + 1e-9)


def embed_text(query: str) -> np.ndarray:
    import torch

    model, processor = load_model()
    inputs = processor.tokenizer([query], return_tensors="pt", padding=True)
    with torch.no_grad():
        features = as_tensor(model.get_text_features(**inputs))
    return normalize(features[0].numpy())


def embed_audio(path: Path) -> np.ndarray:
    """Song -> one vector: embed a few evenly spaced 10s windows and average them."""
    import librosa
    import torch

    model, processor = load_model()
    audio, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)

    if len(audio) <= WINDOW:
        windows = [audio]
    else:
        n = min(MAX_WINDOWS, len(audio) // WINDOW)
        starts = np.linspace(0, len(audio) - WINDOW, n).astype(int)
        windows = [audio[s : s + WINDOW] for s in starts]

    inputs = processor.feature_extractor(
        windows, sampling_rate=SAMPLE_RATE, return_tensors="pt"
    )

    with torch.no_grad():
        features = as_tensor(model.get_audio_features(**inputs))
    return normalize(features.numpy().mean(axis=0))


# ---------- index helpers ----------

def load_index():
    if not INDEX_FILE.exists():
        typer.echo("No index found. Run: musicfind index <folder>")
        raise typer.Exit(1)
    data = np.load(INDEX_FILE, allow_pickle=False)
    return data["vectors"], list(data["paths"]), data["mtimes"]


def print_results(scores: np.ndarray, paths: list, top: int, skip: int | None = None):
    order = np.argsort(scores)[::-1]
    shown = 0
    for i in order:
        if skip is not None and i == skip:
            continue
        shown += 1
        typer.echo(f"{shown:>2}. {scores[i]:.3f}  {Path(paths[i]).stem}")
        if shown >= top:
            break


# ---------- commands ----------

@app.command()
def index(folder: Path = typer.Argument(..., exists=True, file_okay=False)):
    """Embed every song in FOLDER once and save the vectors."""
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in AUDIO_EXTS)
    if not files:
        typer.echo("No audio files found.")
        raise typer.Exit(1)

    # Start from the existing index so only new or changed files get processed.
    known = {}
    if INDEX_FILE.exists():
        vectors, paths, mtimes = load_index()
        known = {p: (vectors[i], mtimes[i]) for i, p in enumerate(paths)}

    entries = {}
    todo = []
    for f in files:
        key, mtime = str(f.resolve()), f.stat().st_mtime
        if key in known and known[key][1] == mtime:
            entries[key] = known[key]
        else:
            todo.append((key, mtime, f))

    typer.echo(f"{len(files)} files found, {len(todo)} to process.")
    with typer.progressbar(todo, label="Indexing") as bar:
        for key, mtime, f in bar:
            try:
                entries[key] = (embed_audio(f), mtime)
            except Exception as e:  # skip unreadable files instead of crashing
                typer.echo(f"\nSkipping {f.name}: {e}")

    keys = list(entries)
    np.savez(
        INDEX_FILE,
        vectors=np.stack([entries[k][0] for k in keys]),
        paths=np.array(keys),
        mtimes=np.array([entries[k][1] for k in keys]),
    )
    typer.echo(f"Saved {len(keys)} songs to {INDEX_FILE}")


@app.command()
def search(
    query: str = typer.Argument(..., help='Description, e.g. "rainy day, mellow acoustic"'),
    top: int = typer.Option(10, "--top", "-n", help="How many results to show"),
):
    """Find songs that match a text description."""
    vectors, paths, _ = load_index()
    scores = vectors @ embed_text(query)  # one score per song
    print_results(scores, paths, top)


@app.command()
def like(
    song: Path = typer.Argument(..., exists=True, dir_okay=False),
    top: int = typer.Option(10, "--top", "-n", help="How many results to show"),
):
    """Find songs that sound like SONG."""
    vectors, paths, _ = load_index()
    key = str(song.resolve())

    if key in paths:  # already indexed: reuse the stored vector
        self_idx = paths.index(key)
        query_vec = vectors[self_idx]
    else:
        self_idx = None
        query_vec = embed_audio(song)

    scores = vectors @ query_vec
    print_results(scores, paths, top, skip=self_idx)  # hide the song itself


if __name__ == "__main__":
    app()