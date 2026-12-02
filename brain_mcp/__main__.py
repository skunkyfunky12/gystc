import argparse
import os
import sys


class _EmbedFailureTracker:
    """Wraps an embedding backend and records whether embed() ever raised.

    index_vault() swallows embed exceptions (prints + continues), so the CLI
    needs this side channel to know the run failed and must not save an empty
    index over a good one or report success."""

    def __init__(self, inner):
        self._inner = inner
        self.failed = False
        self.error = None

    @property
    def dimension(self) -> int:
        return self._inner.dimension

    def embed(self, texts):
        try:
            return self._inner.embed(texts)
        except Exception as exc:
            self.failed = True
            self.error = exc
            raise


def cmd_index(args):
    from pathlib import Path
    from brain_mcp.config import load_config
    from brain_mcp.storage.database import BrainDB
    from brain_mcp.storage.file_lock import WriterLock
    from brain_mcp.indexer.vector_store import VectorStore
    from brain_mcp.indexer.embedder import SentenceTransformerBackend
    from brain_mcp.indexer.consistency import heal_index
    from brain_mcp.indexer.pipeline import index_vault

    config = load_config()
    if args.vault:
        config.vault_path = Path(args.vault)
    if config.vault_path is None or not config.vault_path.is_dir():
        print(f"ERROR: vault_path not set or not a directory: {config.vault_path}", file=sys.stderr)
        sys.exit(1)

    config.data_dir.mkdir(parents=True, exist_ok=True)

    # Single-writer election: only the writer.lock holder may touch index.faiss
    # and the faiss_idx column. A live server/daemon keeps its own in-memory
    # index and would clobber our fresh file within 60s (periodic save) while
    # the DB keeps our ids -> persistently wrong search results. Abort instead.
    lock = WriterLock(config.data_dir / "writer.lock")
    if not lock.acquire():
        if lock.open_failed:
            print("ERROR: could not open writer.lock (permissions/AV scanner?): "
                  f"{lock.open_error}. Aborting instead of risking a concurrent "
                  "rebuild against a live server.", file=sys.stderr)
        else:
            print("ERROR: a GYSTC server/daemon currently owns the index (writer.lock held). "
                  "Stop it first (or let it reconcile on its own), then re-run "
                  "`python -m brain_mcp index`.", file=sys.stderr)
        sys.exit(1)

    db = None
    try:
        db = BrainDB(config.db_path)
        embedder = _EmbedFailureTracker(SentenceTransformerBackend(config.model_name))
        if args.force:
            vectors = VectorStore(dimension=embedder.dimension)
        else:
            vectors = VectorStore.load(config.index_path, dimension=embedder.dimension)
            heal_index(db, vectors)

        print(f"Scanning vault: {config.vault_path}", file=sys.stderr)
        count = index_vault(db, vectors, embedder, config.vault_path,
                            config.folder_to_region, force=args.force,
                            exclude_dirs=config.exclude_dirs)
        if embedder.failed:
            # Embed errors are swallowed inside index_vault. Never report
            # success, and never overwrite a good index.faiss with an empty
            # store (--force with nothing embedded). If vectors WERE added
            # (partial failure), save them: their ids are already stamped in
            # the DB, so the saved file is the consistent state.
            if vectors.size > 0:
                vectors.save(config.index_path)
                kept = "partial index saved; DB stays consistent"
            else:
                kept = "previous index.faiss left untouched"
            print(f"ERROR: embedding failed: {embedder.error}. {kept}; "
                  "affected rows keep faiss_idx=NULL and are re-embedded on the "
                  "next run (after a failed --force, re-run with --force).",
                  file=sys.stderr)
            sys.exit(1)
        if count == 0:
            print("No new/changed notes to embed.", file=sys.stderr)
        vectors.save(config.index_path)
        print(f"Done. Index: {config.index_path} | DB: {config.db_path}", file=sys.stderr)
    finally:
        if db is not None:
            db.close()
        lock.release()


def _measure_search(config, questions) -> dict:
    """Ask the questions against the current index, which is only read.

    Raises ``RuntimeError`` if the result would not describe what users get."""
    from brain_mcp.evaluate import HIT_LEVELS, evaluate
    from brain_mcp.indexer.embedder import SentenceTransformerBackend
    from brain_mcp.indexer.reranker import CrossEncoderReRanker
    from brain_mcp.indexer.vector_store import VectorStore, read_index_stats
    from brain_mcp.storage.database import BrainDB
    from brain_mcp.tools.retrieve import handle_brain_retrieve

    stats = read_index_stats(config.index_path)
    if stats is None or not config.db_path.exists():
        raise RuntimeError(f"no readable index in {config.data_dir}. "
                           "Run `python -m brain_mcp index` first.")
    # A live daemon may be replacing the file right now: never delete it.
    vectors = VectorStore.load(config.index_path, dimension=stats[1], delete_corrupt=False)

    reranker = None
    if config.reranker == "cross-encoder":
        reranker = CrossEncoderReRanker()
        reranker.start_loading()
        if not reranker.wait_ready(timeout=120):
            raise RuntimeError("the configured reranker did not load")

    db = BrainDB(config.db_path)
    try:
        embedder = SentenceTransformerBackend(config.model_name)
        report = evaluate(
            questions,
            search=lambda q: handle_brain_retrieve(db, vectors, embedder, query=q,
                                                   limit=max(HIT_LEVELS), reranker=reranker),
            indexed_paths=db.get_all_note_paths(),
        )
    finally:
        db.close()
    return report


def _print_report(report: dict, diff: dict) -> None:
    from brain_mcp.evaluate import HIT_LEVELS

    summary = report["summary"]
    hits = "  ".join(f"hit@{k} {summary[f'hit@{k}']}/{summary['questions']}" for k in HIT_LEVELS)
    print(f"{hits}  MRR {summary['mrr']:.3f}")
    for query in report["not_indexed"]:
        print(f"  not indexed, left out: {query}")
    for kind, queries in diff.items():
        for query in queries:
            print(f"  {kind}: {query}")


def cmd_eval(args):
    """Measure the search against a question file in ``<data dir>/eval``."""
    import json
    from brain_mcp.config import load_config
    from brain_mcp.evaluate import compare, load_questions
    from brain_mcp.pathguard import resolve_within

    config = load_config()
    folder = config.data_dir / "eval"
    try:
        questions = load_questions(resolve_within(args.questions, folder))
        baseline = (json.loads(resolve_within(args.baseline, folder).read_text(encoding="utf-8"))
                    if args.baseline else None)
        save_to = resolve_within(args.save, folder) if args.save else None
        report = _measure_search(config, questions)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    if save_to is not None:
        save_to.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    diff = compare(baseline, report) if baseline is not None else {"lost": [], "found": []}
    _print_report(report, diff)
    if not report["ranks"]:
        print("ERROR: none of the expected notes is in the index.", file=sys.stderr)
        sys.exit(1)
    if len(diff["lost"]) > len(diff["found"]):
        sys.exit(1)


def cmd_serve(args):
    from brain_mcp.server import mcp
    mcp.run(transport="stdio")
    # mcp.run() returned -> stdin EOF -> the client disconnected. Force a
    # prompt process exit so a worker thread that is mid-embed can't keep this
    # server (and its brain.db handle) alive as an orphan. Lifespan cleanup
    # has already run inside mcp.run().
    sys.stderr.flush()
    os._exit(0)


def cmd_config(args):
    from pathlib import Path
    from brain_mcp.config import (
        BrainConfig, KNOWN_KEYS, VALID_LOG_LEVELS,
        load_config, save_config,
    )
    from brain_mcp.tools.recent import REGION_NAMES

    action = args.config_action

    if action == "show":
        config = load_config()
        print(f"GYSTC Configuration ({config.config_path})")
        print("-" * 60)
        print(f"  vault_path        {config.vault_path or '(not set)'}")
        print(f"  model_name        {config.model_name}")
        print(f"  auto_index        {str(config.auto_index).lower()}")
        print(f"  index_on_startup  {str(config.index_on_startup).lower()}")
        if config.folder_to_region:
            mappings = ", ".join(
                f"{f} -> {REGION_NAMES[i] if 0 <= i < 12 else i}"
                for f, i in config.folder_to_region.items()
            )
            print(f"  folder_to_region  {mappings}")
        else:
            print("  folder_to_region  (empty)")
        print(f"  log_level         {config.log_level}")
        if config.exclude_dirs:
            print(f"  exclude_dirs      {', '.join(config.exclude_dirs)}")
        else:
            print("  exclude_dirs      (none)")
        print("-" * 60)
        if config.db_path.exists():
            try:
                from brain_mcp.storage.database import BrainDB
                db = BrainDB(config.db_path)
                notes = db.get_all_notes()
                db.close()
                print(f"  DB: {config.db_path} ({len(notes)} notes)")
            except Exception as e:
                print(f"  DB: {config.db_path} (error reading: {e})")
        else:
            print(f"  DB: {config.db_path} (not created)")
        if config.index_path.exists():
            # Read-only on purpose: VectorStore.load() DELETES an index whose
            # dimension differs from the one passed in, and this command has no
            # embedder to ask for the right one. Reporting on the index must
            # never destroy it -- least of all here, where the user is running
            # `config show` precisely because search stopped working. The
            # dimension is printed for the same reason: an index built by a
            # different model than the configured one is the case being
            # diagnosed.
            from brain_mcp.indexer.vector_store import read_index_stats
            index_stats = read_index_stats(config.index_path)
            if index_stats is None:
                print(f"  Index: {config.index_path} (unreadable; "
                      "run `python -m brain_mcp index` to rebuild)")
            else:
                count, dims = index_stats
                print(f"  Index: {config.index_path} ({count} vectors, {dims} dims)")
        else:
            print(f"  Index: {config.index_path} (not created)")

    elif action == "set":
        if not args.key:
            print("ERROR: usage: brain_mcp config set <key> <value>", file=sys.stderr)
            sys.exit(1)
        config = load_config()
        key, value = args.key, args.value
        if value is None:
            print(f"ERROR: Missing value. Usage: brain_mcp config set {key} <value>", file=sys.stderr)
            sys.exit(1)

        if key == "vault_path":
            p = Path(value)
            if not p.is_dir():
                print(f"ERROR: Not a directory: {value}", file=sys.stderr)
                sys.exit(1)
            config.vault_path = p
        elif key == "model_name":
            if not value or not value.strip():
                print("ERROR: model_name must not be empty", file=sys.stderr)
                sys.exit(1)
            config.model_name = value.strip()
        elif key in ("auto_index", "index_on_startup"):
            if value.lower() not in ("true", "false"):
                print(f"ERROR: {key} must be true or false", file=sys.stderr)
                sys.exit(1)
            setattr(config, key, value.lower() == "true")
        elif key == "log_level":
            if value.upper() not in VALID_LOG_LEVELS:
                print(f"ERROR: log_level must be one of {sorted(VALID_LOG_LEVELS)}", file=sys.stderr)
                sys.exit(1)
            config.log_level = value.upper()
        elif key == "folder_to_region":
            if "=" not in value:
                print('ERROR: format: folder_to_region "folder name"=INDEX', file=sys.stderr)
                sys.exit(1)
            folder, idx_str = value.rsplit("=", 1)
            folder = folder.strip().strip('"').strip("'")
            try:
                idx = int(idx_str.strip())
                if not (0 <= idx <= 11):
                    raise ValueError
            except ValueError:
                print(f"ERROR: region index must be 0-11, got: {idx_str}", file=sys.stderr)
                sys.exit(1)
            config.folder_to_region[folder] = idx
        elif key == "exclude_dirs":
            config.exclude_dirs = [d.strip() for d in value.split(",") if d.strip()]
        else:
            print(f"ERROR: Unknown key: {key}", file=sys.stderr)
            print(f"Valid keys: {', '.join(sorted(KNOWN_KEYS))}", file=sys.stderr)
            sys.exit(1)

        save_config(config)
        print(f"Set {key} = {getattr(config, key) if key != 'folder_to_region' else config.folder_to_region}")

    elif action == "reset":
        config = load_config()
        answer = input("Reset all settings to defaults? This will clear your vault path. [y/N] ")
        if answer.strip().lower() != "y":
            print("Aborted.")
            return
        new_config = BrainConfig(data_dir=config.data_dir)
        save_config(new_config)
        print("Config reset to defaults.")

    elif action == "init":
        config = load_config()
        if config.config_path.exists() and config.vault_path is not None:
            answer = input(f"Config exists at {config.config_path}. Overwrite? [y/N] ")
            if answer.strip().lower() != "y":
                print("Aborted.")
                return

        print("\nGYSTC Setup")
        print("=" * 40)

        # 1. Vault path
        default_vault = str(config.vault_path) if config.vault_path else ""
        prompt = "\n1. Vault path"
        if default_vault:
            prompt += f" [{default_vault}]"
        prompt += ": "
        vault_input = input(prompt).strip() or default_vault
        if not vault_input:
            print("ERROR: vault_path is required.", file=sys.stderr)
            sys.exit(1)
        vault_path = Path(vault_input)
        if not vault_path.is_dir():
            print(f"ERROR: Not a directory: {vault_path}", file=sys.stderr)
            sys.exit(1)
        md_count = sum(1 for _ in vault_path.rglob("*.md") if ".obsidian" not in _.parts)
        print(f"   Found {md_count} .md files.")
        config.vault_path = vault_path

        # 2. Auto-index
        auto = input("\n2. Enable live-sync (watchdog)? [Y/n] ").strip().lower()
        config.auto_index = auto != "n"
        print(f"   auto_index = {config.auto_index}")

        # 3. Folder-to-region mapping
        top_folders = sorted(
            d.name for d in vault_path.iterdir()
            if d.is_dir() and not d.name.startswith(".")
        )
        if top_folders:
            print("\n3. Folder-to-region mapping")
            print(f"   Detected folders: {', '.join(top_folders)}")
            default_mapping = {
                "00 Index": 8, "01 Lucas": 3, "02 Projekte": 0,
                "03 Agenten": 6, "04 Sessions": 3, "05 Referenzen": 2,
            }
            proposed = {f: default_mapping.get(f, 9) for f in top_folders}
            print("   Proposed mapping:")
            for folder, idx in proposed.items():
                region_name = REGION_NAMES[idx] if 0 <= idx < 12 else "Stammhirn"
                print(f"     {folder} -> {region_name} ({idx})")
            accept = input("   Accept? [Y/n] ").strip().lower()
            if accept != "n":
                config.folder_to_region = proposed
                print("   Mapping accepted.")
            else:
                print("   Skipped. You can set mappings later with: config set folder_to_region \"folder\"=INDEX")

        save_config(config)
        print(f"\nConfig saved: {config.config_path}")

        # 4. Build index
        build = input("\n4. Build index now? [Y/n] ").strip().lower()
        if build != "n":
            from brain_mcp.storage.database import BrainDB
            from brain_mcp.storage.file_lock import WriterLock
            from brain_mcp.indexer.vector_store import VectorStore
            from brain_mcp.indexer.embedder import SentenceTransformerBackend
            from brain_mcp.indexer.consistency import heal_index
            from brain_mcp.indexer.pipeline import index_vault
            import time

            # Same single-writer rule as `brain_mcp index`: never rebuild
            # while a live server/daemon owns index.faiss.
            lock = WriterLock(config.data_dir / "writer.lock")
            if not lock.acquire():
                print("ERROR: a GYSTC server/daemon currently owns the index (writer.lock held). "
                      "Stop it, then run: python -m brain_mcp index", file=sys.stderr)
                sys.exit(1)
            db = None
            try:
                db = BrainDB(config.db_path)
                embedder = _EmbedFailureTracker(SentenceTransformerBackend(config.model_name))
                vectors = VectorStore.load(config.index_path, dimension=embedder.dimension)
                heal_index(db, vectors)
                t0 = time.time()
                count = index_vault(db, vectors, embedder, config.vault_path,
                                    config.folder_to_region, exclude_dirs=config.exclude_dirs)
                if embedder.failed:
                    if vectors.size > 0:
                        vectors.save(config.index_path)
                    print(f"ERROR: embedding failed during initial indexing: {embedder.error}. "
                          "Fix the model setup, then run: python -m brain_mcp index",
                          file=sys.stderr)
                    sys.exit(1)
                vectors.save(config.index_path)
                elapsed = time.time() - t0
                print(f"   Indexed {count} notes in {elapsed:.1f}s.")
            finally:
                if db is not None:
                    db.close()
                lock.release()

        print("\nDone! GYSTC is ready.")
    else:
        print(f"ERROR: Unknown config action: {action}", file=sys.stderr)
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(prog="brain_mcp", description="GYSTC MCP Server")
    sub = parser.add_subparsers(dest="command")

    serve_p = sub.add_parser("serve", help="Start MCP server (default)")
    serve_p.add_argument("--direct", action="store_true",
                         help="Run the in-process stdio server instead of the shared daemon proxy")

    index_p = sub.add_parser("index", help="Build/update vault index")
    index_p.add_argument("--vault", type=str, help="Vault directory path")
    index_p.add_argument("--force", action="store_true", help="Re-embed all notes")

    eval_p = sub.add_parser("eval", help="Measure search quality against a question file")
    eval_p.add_argument("questions", help='File in <data dir>/eval: '
                        '[{"q": "...", "expect": ["path fragment"]}]')
    eval_p.add_argument("--save", help="Write the report to this file in the same folder")
    eval_p.add_argument("--baseline",
                        help="Earlier report; exit 1 if more notes were lost than found")

    config_p = sub.add_parser("config", help="Manage configuration")
    config_p.add_argument("config_action", choices=["init", "show", "set", "reset"],
                          help="init | show | set | reset")
    config_p.add_argument("key", nargs="?", help="Config key (for set)")
    config_p.add_argument("value", nargs="?", help="Config value (for set)")

    daemon_p = sub.add_parser("daemon", help="Run the shared background daemon (HTTP)")
    daemon_p.add_argument("--idle", type=float, default=1800.0,
                          help="Self-shutdown after this many idle seconds (0 = never; default 1800)")

    curate_p = sub.add_parser("curate", help="Vault curation (init/analyze/apply)")
    curate_p.add_argument("curate_args", nargs=argparse.REMAINDER,
                          help="init | analyze | apply (see `curate <cmd> -h`)")

    args = parser.parse_args()
    if args.command == "index":
        cmd_index(args)
    elif args.command == "eval":
        cmd_eval(args)
    elif args.command == "config":
        cmd_config(args)
    elif args.command == "daemon":
        from brain_mcp.daemon.server import run_daemon
        run_daemon(idle_timeout=args.idle)
    elif args.command == "curate":
        from brain_mcp.curation.cli import main as curate_main
        curate_main(args.curate_args)
    else:  # serve
        if getattr(args, "direct", False):
            cmd_serve(args)            # legacy in-process stdio server
        else:
            from brain_mcp.daemon.proxy import run_proxy
            run_proxy()


if __name__ == "__main__":
    main()
