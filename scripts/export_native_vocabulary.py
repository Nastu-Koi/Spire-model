"""Export the native adapter's static public symbols without playing a game."""

import argparse
import json
from pathlib import Path

from main.encoding.fields import fields_of
from main.env.dotnet_runtime import runtime_command
from main.env.engine import AlphaEngine, CliEngine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy", action="store_true", help="Use the archived JSONL adapter")
    parser.add_argument("--engine", type=Path, help="Path to a separately built adapter DLL")
    parser.add_argument("--output", type=Path, default=Path("main/encoding/native_catalog_symbols.json"))
    args = parser.parse_args()
    engine_class = CliEngine if args.legacy else AlphaEngine
    with engine_class(command=runtime_command(args.engine.resolve()) if args.engine else None) as engine:
        catalog = engine.send({"cmd": "public_catalog"})
    if catalog["type"] != "public_catalog" or catalog["vocabulary_catalog_version"] != 1:
        raise ValueError("Unexpected native public catalog version")
    entities = catalog["public"]["entities"]
    if not any(entity["entity_type"] == "map_node" for entity in entities):
        raise ValueError("Rebuild the native adapter before exporting map point types")
    symbols = {
        field.symbol
        for row in (*entities, *catalog["legal"]["candidates"])
        for field in fields_of(row)
    }
    snapshot = dict(
        version=1,
        game_assembly_sha256=catalog["contract"]["game_assembly_sha256"],
        symbols=sorted(symbols),
    )
    args.output.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n")
    print(f"Exported {len(symbols)} symbols to {args.output}")


if __name__ == "__main__":
    main()
