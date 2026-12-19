#!/usr/bin/env python3
"""Add a strictly count-matched label control for the existing XV exposure arm.

Only the region-D labels already in train/X_V_true.json are shuffled. The suite is
read for prompt identity and question metadata only; its held-out gold is never
used. Every base-training row, exposure prompt, row id and row position is kept.

Within-entity comparisons: same cohort, family, entity-masked complete template,
and exact ordered target options. Between-entity comparisons: same cohort,
family, target, complete question template and option orientation relative to
lexically ordered entity ids. This last orientation preserves both canonical
first/second/none counts and displayed A/B/C counts; it is an operational stratum,
not a mathematical bound for every entity-blind learner. Names of compared
entities (including gene annotations) are masked only for defining the group.

A uniform seeded permutation is drawn inside each group, allowing fixed points.
No attempt is made to maximize wrong answers or inspect evaluation labels.
Singletons and homogeneous-label groups are retained and reported. This does not
remove all entity information: unchanged groups, chance matches, correlated
entities and information outside these grouping variables remain.

Outputs: train/X_V_matched.json and out/exposure_matched_build.json.
Usage: python t51_build_exposure_matched.py [--seed 20261209]
The two training seeds should use this same frozen label draw, like X_V_true.
"""
import argparse
import collections
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import re


HERE = Path(__file__).resolve().parent


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def serial(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def messages(row):
    value = row["messages"]
    # Exposure rows are structured lists; no executable deserialization.
    assert isinstance(value, list), row["id"]
    assert [m["role"] for m in value] == ["system", "user", "assistant"]
    assert value[-1]["content"] in ("A", "B", "C")
    return value


def options(user):
    head, rest = user.split("\n\nOptions:\n", 1)
    block, tail = rest.split("\n\n", 1)
    lines = block.splitlines()
    assert len(lines) == 3
    assert all(line.startswith(letter + ". ") for letter, line in zip("ABC", lines))
    names = tuple(line[3:] for line in lines)
    assert names[2] == "no clear difference"
    return head, names, tail


def group_of(row, meta, original_messages):
    msg = messages(row)
    head, opts, tail = options(msg[1]["content"])
    assert msg[0] == original_messages[0]
    original_head, original_opts, original_tail = options(original_messages[1]["content"])
    assert head == original_head and tail == original_tail
    assert sorted(opts) == sorted(original_opts)
    family, form = row["family"], row["form"]
    assert family == meta["family"]
    common = (row["cohort"], family, form, msg[0]["content"])
    if form == "within":
        assert "pid_b" not in meta
        # Entity ids use kind prefixes C_, R_ or G_; the suffix is printed in the
        # prompt. Mask its exact token, and its gene annotation when present.
        entity = meta["pid"].split("_", 1)[1]
        pattern = r"(?<![A-Za-z0-9_])" + re.escape(entity) + r"(?![A-Za-z0-9_])"
        masked, n = re.subn(pattern, "<ENTITY>", head)
        assert n == 1, (row["id"], entity, n)
        masked = re.sub(r"\(gene [^)]+\)", "(gene <GENE>)", masked)
        ordered_names = tuple(sorted(opts[:2]))
        orientation = tuple(ordered_names.index(opt) for opt in opts[:2])
        template = masked + "\n\nOptions:\n" + "\n".join(
            f"{letter}. {opt}" for letter, opt in zip("ABC", opts)
        ) + "\n\n" + tail
        target = tuple(sorted((meta["a"], meta["b"])))
        entities = (meta["pid"],)
        clusters = (meta["cluster"],)
    else:
        assert form == "cross" and "pid_b" in meta
        entities = tuple(sorted((meta["pid"], meta["pid_b"])))
        option_entities = []
        for opt in opts[:2]:
            matches = [pid for pid in entities if opt == pid.split("_", 1)[1]
                       or opt.startswith(pid.split("_", 1)[1] + " (")]
            assert len(matches) == 1, (row["id"], opt, entities)
            option_entities.append(matches[0])
        assert len(set(option_entities)) == 2
        orientation = tuple(entities.index(pid) for pid in option_entities)
        template = head + "\n\nOptions:\n" + "\n".join(
            f"{letter}. <ENTITY{rank}>" for letter, rank in zip("AB", orientation)
        ) + "\nC. " + opts[2] + "\n\n" + tail
        target = meta["target"]
        clusters = tuple(sorted((meta["cluster"], meta["cluster_b"])))
    key = common + (target, orientation, template)
    displayed = "ABC".index(msg[-1]["content"])
    assert int(row["gold"]) == displayed
    canonical = 2 if displayed == 2 else orientation[displayed]
    return serial(key), canonical, orientation, entities, clusters, target, template


def counts(rows):
    return {label: sum(messages(r)[-1]["content"] == label for r in rows)
            for label in "ABC"}


def write_once(path, data):
    """A deterministic rerun may verify an existing artifact, never replace it."""
    encoded = (json.dumps(data, ensure_ascii=False, indent=1) + "\n").encode()
    if path.exists():
        assert path.read_bytes() == encoded, f"Existing artifact differs: {path}"
        return
    with path.open("xb") as handle:
        os.chmod(path, 0o600)
        handle.write(encoded)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--tag", default="", help="suffix for a second label draw (2026-12-09: --seed 20261210 --tag _d2); default keeps the original file names")
    args = ap.parse_args()
    source = HERE / "train/X_V_true.json"
    suite_path = HERE / "suite.json"
    base_path = HERE.parent / "data/sft_joint.json"
    old_path = HERE / "train/X_V_perm.json"
    rows = json.loads(source.read_text())
    base = json.loads(base_path.read_text())
    # Do not retain or read held-out labels from suite records.
    lookup = {q["id"]: (q["meta"], q["messages"][:2])
              for q in json.loads(suite_path.read_text())}
    indices = [i for i, row in enumerate(rows) if row["id"].startswith("ukb|xv|")]
    assert len({row["id"] for row in rows}) == len(rows)
    base_by_id = {row["id"]: row for row in base}
    non_exposure = [r for r in rows if not r["id"].startswith("ukb|xv|")]
    assert len(non_exposure) == len(base_by_id)
    assert all(row == base_by_id[row["id"]] for row in non_exposure)
    grouped = collections.defaultdict(list)
    details = {}
    for i in indices:
        row = rows[i]
        assert row["label_source"].startswith("region D only")
        meta, prompt = lookup[row["qid"]]
        details[i] = group_of(row, meta, prompt)
        grouped[details[i][0]].append(i)
    result = copy.deepcopy(rows)
    rng = random.Random(args.seed)
    audit = []
    totals = collections.Counter()
    per_form = collections.defaultdict(collections.Counter)
    for key, members in sorted(grouped.items()):
        members = sorted(members, key=lambda i: rows[i]["id"])
        donors = members[:]
        rng.shuffle(donors)
        expected = collections.Counter(details[i][1] for i in members)
        actual = collections.Counter()
        metrics = collections.Counter(rows=len(members), groups=1)
        if len(members) == 1:
            metrics["singleton_rows"] = 1
        if len(expected) == 1:
            metrics["homogeneous_rows"] = len(members)
        else:
            metrics["heterogeneous_rows"] = len(members)
        for i, donor in zip(members, donors):
            canonical = details[donor][1]
            orientation = details[i][2]
            label = 2 if canonical == 2 else orientation.index(canonical)
            result[i]["gold"] = label
            result[i]["messages"][-1]["content"] = "ABC"[label]
            result[i]["label_source"] = (
                "region D only (analyst's 95% rule); label shuffled within the "
                "frozen template/target/option-order stratum"
            )
            actual[canonical] += 1
            metrics["same_source_row"] += i == donor
            metrics["same_entity_or_pair"] += details[i][3] == details[donor][3]
            metrics["same_cluster_or_pair"] += details[i][4] == details[donor][4]
            metrics["answer_unchanged"] += label == int(rows[i]["gold"])
        assert actual == expected
        assert counts([rows[i] for i in members]) == counts([result[i] for i in members])
        form = rows[members[0]]["form"]
        per_form[form].update(metrics)
        totals.update(metrics)
        audit.append(dict(
            group_sha256=hashlib.sha256(key.encode()).hexdigest(),
            cohort=rows[members[0]]["cohort"], family=rows[members[0]]["family"],
            form=form, target=details[members[0]][5],
            option_orientation=details[members[0]][2],
            template_sha256=hashlib.sha256(details[members[0]][6].encode()).hexdigest(),
            metrics=dict(metrics), canonical_counts={str(k): v for k, v in sorted(expected.items())},
            displayed_counts=counts([rows[i] for i in members]),
            rows=[rows[i]["id"] for i in members],
            donor_rows=[rows[i]["id"] for i in donors],
        ))
    index_set = set(indices)
    for i, (original, matched) in enumerate(zip(rows, result)):
        assert original["id"] == matched["id"]
        if i not in index_set:
            assert original == matched
        else:
            assert original["messages"][:-1] == matched["messages"][:-1]
            ignored = {"gold", "messages", "label_source"}
            assert {k: v for k, v in original.items() if k not in ignored} == {
                k: v for k, v in matched.items() if k not in ignored}
    strata = collections.defaultdict(list)
    for i in indices:
        strata[(rows[i]["family"], rows[i]["form"])].append(i)
    by_type = {}
    for key, ix in sorted(strata.items()):
        truth_counts = counts([rows[i] for i in ix])
        matched_counts = counts([result[i] for i in ix])
        assert truth_counts == matched_counts
        by_type["|".join(key)] = dict(rows=len(ix), true=truth_counts, matched=matched_counts)
    exposure_counts = counts([rows[i] for i in indices])
    assert exposure_counts == counts([result[i] for i in indices])
    assert collections.Counter(r["messages"][-1]["content"] if isinstance(r["messages"], list)
                               else r["messages"] for r in rows) == collections.Counter(
        r["messages"][-1]["content"] if isinstance(r["messages"], list) else r["messages"]
        for r in result)
    old_by_id = {r["id"]: r for r in json.loads(old_path.read_text())}
    assert all(old_by_id[rows[i]["id"]]["messages"][:-1] == rows[i]["messages"][:-1]
               for i in indices)
    old_counts = counts([old_by_id[rows[i]["id"]] for i in indices])
    output = HERE / f"train/X_V_matched{args.tag}.json"
    write_once(output, result)
    report = dict(
        control="XV within-stratum label permutation; all original rows retained",
        seed=args.seed, training_seeds_share_one_frozen_label_draw=True,
        input_sha256={str(p.relative_to(HERE.parent)): sha256(p)
                      for p in (source, suite_path, base_path, old_path)},
        output_sha256=sha256(output), total_training_rows=len(rows),
        untouched_base_rows=len(non_exposure), exposure_rows=len(indices),
        grouping=dict(
            within="cohort/family + complete entity-masked template + exact ordered target options",
            cross="cohort/family/target + complete question template + option orientation relative to lexically sorted entity ids",
            reason_for_cross_orientation="Preserves both canonical first/second/none and displayed A/B/C counts; not a universal entity-blind bound",
        ),
        guarantees=["same rows, row order, ids and prompts as XV true", "all base rows unchanged",
                    "canonical and displayed label counts equal in every group",
                    "displayed counts equal by family/form and globally", "no held-out gold used"],
        limitations=["singleton and homogeneous-label groups cannot change their answers",
                     "chance label matches and fixed donor points are allowed",
                     "same entity clusters may donate to each other",
                     "does not eliminate every possible entity or lexical signal"],
        totals=dict(totals), per_form={k: dict(v) for k, v in sorted(per_form.items())},
        total_extra=len(indices), group_count=len(grouped),
        singleton_rows=totals["singleton_rows"], mixed_label_rows=totals["heterogeneous_rows"],
        same_label_pct=100*totals["answer_unchanged"]/len(indices),
        global_none=dict(true=exposure_counts["C"], matched=exposure_counts["C"],
                         reassigned=old_counts["C"]),
        exposure_label_counts=dict(true=exposure_counts, matched=exposure_counts,
                                   original_reassigned=old_counts),
        label_none_percent={"true":100*exposure_counts["C"]/len(indices),
                            "matched":100*exposure_counts["C"]/len(indices),
                            "original_reassigned":100*old_counts["C"]/len(indices)},
        answer_unchanged_percent=100*totals["answer_unchanged"]/len(indices),
        heterogeneous_row_percent=100*totals["heterogeneous_rows"]/len(indices),
        per_family_form=by_type, groups=audit,
    )
    write_once(HERE / f"out/exposure_matched_build{args.tag}.json", report)
    print(json.dumps({k:v for k,v in report.items() if k not in ("groups", "per_family_form")}, indent=1))


if __name__ == "__main__":
    main()
