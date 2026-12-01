"""Compile the reviewed positive labels and simple native OnPlay bindings for build 24724944."""

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENCODING = ROOT / "main/encoding"
ASSEMBLIES = {
    "sts2.dll": "14b57dbaee1b58cb919625a662831054fd714b3b75b13b7449eac0e95b98a3e4",
    "sts2.dll.original": "0861bfa1df347538d932f22d580e75420f08082792eb914e53b4882764acdbe9",
}
# Accept only the entire straight-line method: optional animation and one application.
ON_PLAY = re.compile(
    r"protected override async Task OnPlay\(PlayerChoiceContext choiceContext, CardPlay cardPlay\)"
    r"\s*\{\s*(?:await CreatureCmd\.TriggerAnim\([^;{}]+\);\s*)?"
    r"await PowerCmd\.Apply<(?P<power>\w+)>\(choiceContext, base\.Owner\.Creature, "
    r"(?:(?P<amount>\d+)m|base\.DynamicVars(?:\[\"(?P<key>\w+)\"\]|\.(?P<property>\w+))\.(?P<access>BaseValue|IntValue)), "
    r"base\.Owner\.Creature, this\);\s*\}"
)


def compile_catalog(source, cards, *, lib_dir):
    review = json.loads(source)
    if review["schema"] != "autospire-reviewed-mechanism-tags-v1" or review["game_build"] != "24724944":
        raise ValueError("Unsupported mechanism review or game build")
    for name, expected in ASSEMBLIES.items():
        if hashlib.sha256((Path(lib_dir) / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Wrong game assembly for this review: {name}")
    labels = review["vocabulary"]["labels"]
    definitions = {x["code"]: x["definition"] for x in labels}
    models = {model: [] for model in review["reviewed_model_ids"]}
    native = json.loads((ENCODING / "native_catalog_symbols.json").read_text())
    if (len(definitions) != len(labels) or len(models) != len(review["reviewed_model_ids"])
            or native["game_assembly_sha256"] != ASSEMBLIES["sts2.dll"]
            or not {"content_id=" + key for key in models} <= set(native["symbols"])):
        raise ValueError("Invalid reviewed vocabulary or model IDs")
    for entry in review["accepted_labels"]:
        tags = models[entry["model_id"]]
        tag = entry["code"]
        if tag not in definitions or tag in tags or not entry["evidence"] or not all(
            ref in review["evidence_sources"] for ref in entry["evidence"]
        ):
            raise ValueError(f"Invalid assignment: {entry['model_id']} {tag}")
        tags.append(tag)
    for tags in models.values():
        tags.sort()

    ids = defaultdict(list)
    for model in models:
        family, name = model.split(".", 1)
        ids[family, name.replace("_", "")].append(model)
    applications = {}
    variable_set = cards.parents[1] / "Localization/DynamicVars/DynamicVarSet.cs"
    property_keys = dict(re.findall(r'(\w+) => [^;]*?_vars\["(\w+)"\];', variable_set.read_text()))
    for path in sorted(cards.glob("*.cs")):
        method = ON_PLAY.search(path.read_text())
        if not method:
            continue
        card = ids["CARD", path.stem.upper()]
        power = ids["POWER", method["power"].upper()]
        if len(card) != 1 or len(power) != 1 or not {"operation.apply_power", "trigger.on_use_or_play"} <= set(models[card[0]]):
            continue
        binding = {"power": power[0]}
        if method["amount"]:
            binding["amount"] = int(method["amount"])
        else:
            binding["variable"] = method["key"] or property_keys[method["property"]]
            if method["access"] == "IntValue":
                binding["integer"] = True
        applications[card[0]] = binding
    if "CARD.JUGGERNAUT" not in applications:
        raise ValueError("Expected decompiled Cards directory for this build")
    return dict(version=1, game_build=review["game_build"], assemblies=sorted(ASSEMBLIES.values()),
                review_sha256=hashlib.sha256(source).hexdigest(), definitions=definitions,
                models=models, applications=applications)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    parser.add_argument("--lib-dir", type=Path, required=True, help="Directory containing build 24724944 sts2.dll assemblies")
    parser.add_argument("--ilspycmd", default="ilspycmd", help="Path to ILSpy's command-line tool")
    parser.add_argument("--output", type=Path, default=ENCODING / "reviewed_mechanisms.json")
    args = parser.parse_args()
    game = args.lib_dir / "sts2.dll"
    with tempfile.TemporaryDirectory() as directory:
        subprocess.run([args.ilspycmd, "--disable-updatecheck", "-p", "--nested-directories", "-r",
                        str(game.parent), "-o", directory, str(game)], check=True)
        cards = Path(directory) / "MegaCrit/Sts2/Core/Models/Cards"
        catalog = compile_catalog(args.review.read_bytes(), cards, lib_dir=args.lib_dir)
    # One reviewable row per content ID.
    rows = []
    for key, value in catalog.items():
        if isinstance(value, dict):
            entries = [f"    {json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}" for k, v in sorted(value.items())]
            encoded = "{\n" + ",\n".join(entries) + "\n  }"
        else:
            encoded = json.dumps(value)
        rows.append(f"  {json.dumps(key)}: {encoded}")
    args.output.write_text("{\n" + ",\n".join(rows) + "\n}\n")
    print(f"{len(catalog['definitions'])} labels, {len(catalog['models'])} models, {len(catalog['applications'])} native bindings")


if __name__ == "__main__":
    main()
