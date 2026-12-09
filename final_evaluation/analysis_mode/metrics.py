"""Deterministic question-level analysis and independent-rater statistics."""

from collections import Counter, defaultdict
from dataclasses import dataclass, fields
from math import floor
from random import Random
from statistics import mean, stdev

from session_analyzer.analysis import stats

from ..dataset import QIDS, TYPES
from ..hovie import COMPARISON_BASIS, HOVIE_CONDITIONS, LEGACY_VARIANTS, NOTE_READY, hovie_variants
from ..scoring.store import SUBSCORES, components, scoring_rubric
from ..storage import CONDITIONS
from .execution_settings import TIMING_LIMITATION
from .inputs import score_vector
from .resources import performance

EXPERIMENT1 = ("a", "b", "c", "full")
SEED, REPEATS = 75_281, 10_000
LABELS = {"a": "A", "b": "B", "c": "C", "full": "Full (D)", "recent_window": "Baseline",
          NOTE_READY: "Hovie · Note ready", "hovie_5s": "Hovie 5 s", "hovie_30s": "Hovie 30 s"}


def percentile(ordered, p):
    if not ordered:
        return None
    index = (len(ordered) - 1) * p
    lower = floor(index)
    return ordered[lower] + (ordered[min(lower + 1, len(ordered) - 1)] - ordered[lower]) * (index - lower)


def distribution(values):
    values = sorted(x for x in values if x is not None)
    summary = stats(values)
    return {**summary, "sd": stdev(values) if len(values) > 1 else None, "min": min(values, default=None),
            "p05": percentile(values, .05), "q1": percentile(values, .25), "q3": percentile(values, .75),
            "p95": percentile(values, .95)}


def average(values):
    return mean(values) if values else None


def rate(numerator, denominator):
    return 100 * numerator / denominator if denominator else None


def agreement(pairs, *, pool=True):
    """Ordinal 0–2 pair counts, unweighted and quadratic Cohen's kappa."""
    size = len(pairs)
    matrix = [[0] * 3 for _ in range(3)]
    diffs = Counter()
    for a, b in pairs:
        matrix[a][b] += 1
        diffs[a - b] += 1
    left, right = list(map(sum, matrix)), list(map(sum, zip(*matrix)))

    def kappa(weight):
        observed = sum(matrix[i][j] * weight(i, j) for i in range(3) for j in range(3)) / size
        expected = sum(left[i] * right[j] * weight(i, j) for i in range(3) for j in range(3)) / size**2
        return 1 - observed / expected if expected else None

    k, wk = (kappa(lambda i, j: i != j), kappa(lambda i, j: (i - j)**2 / 4)) if size >= 2 and pool else (None, None)
    reason = ("서로 다른 평가자 쌍" if not pool else "유효 쌍 2개 미만" if size < 2
              else "기대 불일치가 0" if wk is None else None)
    return {"n": size, "exact_pct": rate(diffs[0], size), "cohen_kappa": k, "quadratic_kappa": wk,
            "kappa_na_reason": reason, "mad": average([abs(a - b) for a, b in pairs]),
            "mean_difference": average([a - b for a, b in pairs]),
            "difference_counts": {str(i): diffs[i] for i in range(-2, 3)},
            **{f"abs_{i}_count": sum(n for d, n in diffs.items() if abs(d) == i) for i in range(3)},
            **{f"abs_{i}_pct": rate(sum(n for d, n in diffs.items() if abs(d) == i), size) for i in range(3)},
            "left_distribution": left, "right_distribution": right, "cross_table": matrix}


def condition_of(row):
    return HOVIE_CONDITIONS.get(row.get("variant"), row["condition_id"])


def score_02(vector):
    return mean(vector.values()) if vector else None


def quality(rows, key="system_score"):
    valid = [r[key] for r in rows if r[key] is not None]
    general = [r[key] for r in rows if r["question_type"] != TYPES[2] and r[key] is not None]
    counts = Counter(general)
    failures = sum(r["generation_failed"] is True for r in rows)
    return {"qa_n": len(general),
            **{f"{name}_pct": rate(counts[i], len(general)) for i, name in ((2, "exact"), (1, "partial"), (0, "wrong"))},
            "normalized_quality_pct": rate(sum(valid), len(valid) * 2),
            "generated_quality_pct": rate(sum(valid) - sum(general), (len(valid) - len(general)) * 2),
            "expected_questions": len(rows), "valid_questions": len(valid), "missing_questions": len(rows) - len(valid),
            "generation_failures": failures,
            "generation_failures_pct": rate(failures, sum(r["generation_failed"] is not None for r in rows)),
            "exact_n": counts[2], "partial_n": counts[1], "wrong_n": counts[0],
            "qa_mean": average(general), "qa_sd": stdev(general) if len(general) > 1 else None,
            "qa_normalized_pct": rate(sum(general), len(general) * 2),
            "generated_n": len(valid) - len(general)}


def generated(rows, key):
    vectors = [r[key] for r in rows if r["question_type"] == TYPES[2] and r[key] is not None]
    totals = [sum(v.values()) for v in vectors]
    return [{ "component": part, **distribution(values), "scale_max": maximum,
              "normalized_pct": rate(sum(values), len(values) * maximum),
              "distribution": {str(i): values.count(i) for i in range(maximum + 1)}}
            for part, maximum, values in [*((p, 2, [v[p] for v in vectors]) for p in SUBSCORES), ("total", 6, totals)]]


def key_of(r):
    return r["lecture_id"], r["run_id"], r["question_id"]


def matched(rows, conditions, field="system_score"):
    groups = defaultdict(dict)
    for r in rows:
        if r["condition"] in conditions:
            groups[key_of(r)][r["condition"]] = r
    return [tuple(group[c] for c in conditions) for _, group in sorted(groups.items())
            if all(c in group and (field is None or group[c][field] is not None) for c in conditions)]


def paired(rows, timing, left, right, key):
    pairs = matched(rows, (left, right), key)
    differences = [a[key] - b[key] for a, b in pairs]
    general = [(a[key], b[key]) for a, b in pairs if a["question_type"] != TYPES[2]]
    pa, pb = (rate(sum(pair[i] == 2 for pair in general), len(general)) for i in range(2))
    timing_pairs = matched(timing, (left, right), None)
    times = {}
    for metric, common in (("first_response_s", "evaluation_submit_to_first_s"),
                           ("total_response_s", "evaluation_submit_to_done_s")):
        measured = common if right == NOTE_READY else metric
        diffs = [a[measured] - b[measured] for a, b in timing_pairs
                 if a.get(measured) is not None and b.get(measured) is not None]
        times[f"{metric}_pairs"] = len(diffs)
        times[f"{metric}_difference"] = average(diffs)
    return {"left": left, "right": right, "n": len(pairs), "qa_n": len(general),
            "left_exact_pct": pa, "right_exact_pct": pb, "accuracy_difference_pp": pa - pb if pa is not None else None,
            "relative_improvement_pct": rate(pa - pb, pb) if pb else None,
            "mean_score_difference": average(differences), "quality_difference_pp": rate(sum(differences), 2 * len(pairs)),
            "wins": sum(d > 0 for d in differences), "ties": differences.count(0),
            "losses": sum(d < 0 for d in differences),
            "timing_basis": ("두 시스템의 질문 전송부터 첫 본문·응답 완료까지, 두 관측값이 있는 문항"
                             if right == NOTE_READY else "실제 조건 시작 / 이전 Hovie 요청 후 계측"), **times}


def bootstrap(samples, repetitions=REPEATS, seed=SEED):
    """Each sample is (lecture, question statistic or paired difference)."""
    strata = defaultdict(list)
    for lecture, value in samples:
        strata[lecture].append(value)
    result = {"n": len(samples), "lectures": len(strata), "repetitions": repetitions, "seed": seed,
              "estimate": average([v for _, v in samples]), "low95": None, "high95": None}
    if not repetitions or len(samples) < 2:
        return result
    rng = Random(seed)
    ordered = [strata[k] for k in sorted(strata)]
    draws = sorted(sum(sum(rng.choices(stratum, k=len(stratum))) for stratum in ordered) / len(samples)
                   for _ in range(repetitions))
    return {**result, "low95": percentile(draws, .025), "high95": percentile(draws, .975)}


@dataclass(frozen=True)
class Filters:
    lecture: str = ""
    question_type: str = ""
    condition: str = ""
    question_kind: str = ""
    scope: str = ""
    rater: str = "human"
    generation: str = ""
    retry: str = ""

    def values(self):
        return {f.name: getattr(self, f.name) for f in fields(self)}

    def includes(self, row):
        generated = row["question_type"] == TYPES[2]
        failure = row["generation_failed"]
        return ((not self.lecture or row["lecture_id"] == self.lecture)
                and (not self.question_type or row["question_type"] == self.question_type)
                and (not self.condition or row["condition"] == self.condition)
                and (not self.question_kind or generated == (self.question_kind == "generated"))
                and (not self.scope or row["scope"] == self.scope)
                and (not self.generation or failure is (self.generation == "failed"))
                and (not self.retry or row["retried"] is (self.retry == "retry")))


def reliability(review, filters):
    groups = defaultdict(list)
    for lecture in review.lectures.values():
        if filters.lecture and lecture.lecture_id != filters.lecture:
            continue
        pair = " / ".join(sorted(lecture.humans))
        metadata = {r["answer_id"]: r for r in lecture.original["answer_map"]}
        attempt_counts = Counter(r["answer_id"] for r in lecture.original["run"]["attempts"])
        for q, answer, a, b in lecture.pairs():
            aid = answer["answer_id"]
            row = metadata[aid]
            scope = "additional" if row.get("variant") == "additional_30s" else "base"
            shape = {"lecture_id": lecture.lecture_id, "question_type": q["question_type"], "scope": scope,
                     "condition": condition_of(row), "generation_failed": row["generation_failed"],
                     "retried": attempt_counts[aid] > 1 if attempt_counts[aid] else None}
            if not filters.includes(shape):
                continue
            sa, sb = score_vector(a, q), score_vector(b, q)
            for part in components(q):
                for group, identity in (("lecture", lecture.lecture_id), ("evaluator_pair", pair), ("overall", "all")):
                    groups[group, identity, scope, part, "all"].append((sa[part], sb[part]))
                    if group == "lecture":
                        groups[group, identity, scope, part, q["question_type"]].append((sa[part], sb[part]))
    return [{"group": group, "identity": identity, "scope": scope, "component": part, "question_type": qtype,
             **agreement(scores, pool=group != "overall")}
            for (group, identity, scope, part, qtype), scores in sorted(groups.items())]


def raw_rows(review):
    consensus = {key: (a, b, saved) for key, _, _, _, _, _, a, b, saved in review.consensus()}
    rows, questions, decisions = [], [], []
    for lecture in review.lectures.values():
        orig, run = lecture.original, lecture.original["run"]
        if not orig["blind"]:
            continue
        variants = hovie_variants(run)
        base = (*CONDITIONS, HOVIE_CONDITIONS[variants[0]])
        q_lookup = {q["question_id"]: q for q in lecture.questions}
        mapping = {(r["question_id"], condition_of(r)): r for r in orig["answer_map"]}
        run_fields = {"lecture_id": lecture.lecture_id, "run_id": lecture.run_id,
                      "dataset_version": orig["manifest"]["dataset_version"],
                      "package_id": orig["blind"]["package_id"], "package_hash": orig["blind"]["package_hash"]}
        attempts = Counter(a["answer_id"] for a in run["attempts"])
        for qid in QIDS:
            q = q_lookup[qid]
            qmeta = {**run_fields, **{k: v for k, v in q.items() if k != "answers"}, "rubric": scoring_rubric(q)}
            questions.append(qmeta)
            answers = {a["answer_id"]: a["answer"] for a in q["answers"]}
            conditions = (*base, "hovie_30s") if variants == LEGACY_VARIANTS and q["question_type"] == TYPES[-1] else base
            for cond in conditions:
                mapped = mapping.get((qid, cond), {})
                aid = mapped.get("answer_id")
                key = f"{lecture.run_id}/{aid}"
                a, b, saved = consensus.get(key, (None, None, None))
                agreed = review.score(key, a, b, saved)
                failed = mapped.get("generation_failed")
                derived = dict.fromkeys(components(q), 0) if failed is True else agreed
                claude_row = lecture.claude_rows.get(aid)
                claude_vector = score_vector(claude_row, q) if claude_row and claude_row["status"] == "scored" else None
                claude_system = dict.fromkeys(components(q), 0) if failed is True and claude_vector else claude_vector
                human_rows = {rater: ratings[aid] for rater, ratings in lecture.human_rows.items() if aid in ratings}
                system_reason = ("generation_failed" if failed is True else "missing_answer" if not aid
                                 else "human_score_missing" if agreed is None else None)
                claude_status = (claude_row["status"] if claude_row else
                                 "not_received" if aid and lecture.claude else
                                 "file_missing" if aid else "answer_missing")
                result = {
                    "lecture_id": lecture.lecture_id, "question_id": qid, "condition": cond, "answer_id": aid,
                    "question_type": q["question_type"], "scope": "additional" if cond == "hovie_30s" else "base",
                    "generation_failed": failed, "answer": answers.get(aid), "retried": (
                        attempts[aid] > 1 if aid and cond in CONDITIONS and attempts[aid] else None),
                    "human_1": a, "human_2": b, "human_originals": human_rows, "consensus": agreed,
                    "consensus_method": "manual" if saved else "same_scores" if agreed else None,
                    "consensus_record": saved, "system_vector": derived, "system_score": score_02(derived),
                    "system_score_reason": system_reason, "claude_vote": claude_vector, "claude_status": claude_status,
                    "claude_system_vector": claude_system, "claude_system_score": score_02(claude_system),
                    "claude_result": claude_row, "evidence": q["evidence"], "evaluators": sorted(lecture.humans), **run_fields,
                }
                for name, vector in (("human_1", a), ("human_2", b), ("consensus", agreed),
                                     ("claude", claude_vector), ("system", derived)):
                    result[name + "_total"] = sum(vector.values()) if vector else None
                    for part in SUBSCORES:
                        result[f"{name}_{part}"] = vector.get(part) if vector else None
                rows.append(result)
                if agreed:
                    decisions.append({**run_fields, "question_id": qid, "answer_id": aid, "condition": cond,
                                      "method": result["consensus_method"], "scores": agreed, "decision": saved,
                                      "evaluators": sorted(lecture.humans),
                                      "scoring_ids": [lecture.humans[e]["scoring_id"] for e in sorted(lecture.humans)],
                                      "human_1": a, "human_2": b})
    return rows, questions, decisions


def claude_analysis(rows, base):
    groups, outliers, coverage = defaultdict(list), [], Counter()
    for r in rows:
        vote = r["claude_vote"]
        coverage[r["scope"], r["condition"], r["claude_status"]] += 1
        if not vote:
            continue
        for name in ("human_1", "human_2", "consensus"):
            h = r[name]
            if not h:
                continue
            evaluator = (r["evaluators"][int(name[-1]) - 1] if name != "consensus" else "consensus")
            for component, value in h.items():
                pair = value, vote[component]
                for group, identity, pool in (("combined", "all", name == "consensus"),
                                              ("lecture", r["lecture_id"], True),
                                              ("evaluator", evaluator, True),
                                              ("question_type", r["question_type"], name == "consensus"),
                                              ("condition", r["condition"], name == "consensus")):
                    groups[name, group, identity, r["scope"], component, pool].append(pair)
        if r["consensus"] and r["consensus"] != vote:
            outliers.append({**r, "human_minus_claude": score_02(r["consensus"]) - score_02(vote)})
    matched_base = [group for group in matched(rows, base, "system_score")
                    if all(r["claude_vote"] is not None for r in group)]
    ranking = []
    for condition in base:
        subset = [r for group in matched_base for r in group if r["condition"] == condition]
        for rater, field in (("human", "system_score"), ("claude", "claude_system_score")):
            ranking.append({"condition": condition, "rater": rater, **quality(subset, field)})
    for row in ranking:
        same_rater = [candidate for candidate in ranking if candidate["rater"] == row["rater"]]
        for metric in ("exact_pct", "normalized_quality_pct"):
            v = row[metric]
            row[metric + "_rank"] = (1 + sum(candidate[metric] > v for candidate in same_rater
                                             if candidate[metric] is not None)) if v is not None else None
    for r in ranking:
        other = next(x for x in ranking if x["condition"] == r["condition"] and x["rater"] != r["rater"])
        for metric in ("exact_pct", "normalized_quality_pct"):
            rank_key = metric + "_rank"
            r[metric + "_rank_agrees"] = None if r[rank_key] is None else r[rank_key] == other[rank_key]
    return {
        "claude_validation": [{"comparison": name, "group": group, "identity": identity, "scope": scope, "component": component,
                               **agreement(pairs, pool=pool)}
                              for (name, group, identity, scope, component, pool), pairs in sorted(groups.items())],
        "claude_coverage": [{"scope": s, "condition": c, "status": state, "n": n}
                            for (s, c, state), n in sorted(coverage.items())],
        "claude_ranking": ranking, "claude_disagreements": outliers,
    }


def analyze(review, filters=Filters(), *, repetitions=0, seed=SEED):
    progress = review.progress()
    confirmed = review.human_confirmed
    types = Counter(q["question_type"] for lec in review.lectures.values()
                    for q in lec.original["run"]["dataset"]["questions"])
    issues = list(progress["issues"])
    tables = {
        "progress": progress["lectures"], "data_quality": [{"issue": issue} for issue in issues],
        "execution_settings": review.execution.settings, "execution_environment": review.execution.environments,
        "question_counts": [{"question_type": q, "actual": types[q], "target": 10} for q in TYPES],
        "reliability": reliability(review, filters if confirmed else Filters()), "incomplete_runs": incomplete_runs(review),
    }
    protocols = {hovie_variants(lecture.original["run"]) for lecture in review.lectures.values()
                 if lecture.original["blind"]}
    legacy = protocols == {LEGACY_VARIANTS}
    hovie = "hovie_5s" if legacy else NOTE_READY
    base = (*CONDITIONS, hovie)
    experiment2 = ("recent_window", hovie, "full")
    latest_conditions = ("full", hovie, "hovie_30s") if legacy else ("full", hovie)
    result = {"status": progress["stage"], "synthetic": review.synthetic, "human_confirmed": confirmed,
              "analysis_final": confirmed and review.version["final_at"] is not None, "progress": progress, "tables": tables,
              "timing_limitation": TIMING_LIMITATION if legacy else TIMING_LIMITATION + " " + COMPARISON_BASIS,
              "hovie_condition": hovie,
              "settings": {"filters": filters.values(), "bootstrap_repetitions": repetitions, "bootstrap_seed": seed,
                           "bootstrap_method": "question pairs stratified by lecture; percentile (linear)"}}
    if not confirmed:
        return result
    rows, qs, decisions = raw_rows(review)
    rows = [r for r in rows if filters.includes(r)]
    keys = {key_of(r) for r in rows}
    scope = [r for r in rows if r["scope"] == "base"]
    vector = "system_vector" if filters.rater == "human" else "claude_system_vector"
    score = "system_score" if filters.rater == "human" else "claude_system_score"
    perf = performance(review, rows, distribution, matched, latest_conditions=latest_conditions)
    timing = perf["latency_rows"]
    tables.update(perf)
    tables.update(claude_analysis(rows, base))
    tables["questions"] = [q for q in qs if key_of(q) in keys]
    tables["raw_results"] = rows
    answers = {(key_of(r), r["answer_id"]) for r in rows}
    tables["consensus_log"] = [d for d in decisions if (key_of(d), d["answer_id"]) in answers]
    tables["quality"] = [{"condition": c, **quality([r for r in scope if r["condition"] == c], score)} for c in base]
    by_condition = {r["condition"]: r for r in tables["quality"]}
    tables["experiment1"] = [by_condition[c] for c in EXPERIMENT1]
    tables["experiment2"] = [by_condition[c] for c in experiment2]
    quality_groups = defaultdict(list)
    for r in scope:
        quality_groups["lecture", r["lecture_id"], r["condition"]].append(r)
        quality_groups["type", r["question_type"], r["condition"]].append(r)
    for kind, name in (("lecture", "lectures"), ("type", "question_types")):
        tables[name] = [{("lecture_id" if kind == "lecture" else "question_type"): group,
                         "condition": cond, **quality(members, score)} for (typ, group, cond), members
                        in sorted(quality_groups.items()) if typ == kind]
    tables["problem_generation"] = [{"condition": c, **item} for c in base
                                   for item in generated([r for r in scope if r["condition"] == c], vector)]
    tables["paired_comparison"] = [paired(scope, timing, "full", other, score) for other in base if other != "full"]
    latest = [r for r in rows if r["question_type"] == TYPES[-1] and r["condition"] in latest_conditions]
    latest_pairs = matched(latest, latest_conditions, score)
    tables["hovie_additional"] = [{"condition": c, **quality([p[i] for p in latest_pairs], score)}
                                 for i, c in enumerate(latest_conditions)]
    tables["hovie_deltas"] = [{"lecture_id": f["lecture_id"], "run_id": f["run_id"], "question_id": f["question_id"],
                             "full": f[score], "hovie_5s": h5[score], "hovie_30s": h30[score],
                             "hovie_30_minus_5": h30[score] - h5[score],
                             "full_minus_5": f[score] - h5[score], "full_minus_30": f[score] - h30[score]}
                            for f, h5, h30 in latest_pairs] if legacy else [
        {"lecture_id": f["lecture_id"], "run_id": f["run_id"], "question_id": f["question_id"],
         "full": f[score], NOTE_READY: h[score], "full_minus_hovie": f[score] - h[score]} for f, h in latest_pairs
    ]
    tables["hovie_missing"] = [{k: r[k] for k in ("lecture_id", "run_id", "question_id", "condition", "answer_id")} |
                              {"reason": r["system_score_reason"] if score == "system_score" else r["claude_status"]}
                              for r in latest if r[score] is None]
    ci = []
    for condition in base:
        scores = [r for r in scope if r["condition"] == condition and r[score] is not None]
        for name in ("exact_pct", "normalized_quality_pct"):
            samples = [(r["lecture_id"], 100 * (r[score] == 2) if name == "exact_pct" else 50 * r[score])
                       for r in scores if name != "exact_pct" or r["question_type"] != TYPES[2]]
            ci.append({"condition": condition, "metric": name, **bootstrap(samples, repetitions, seed)})
    for comp in experiment2[:-1]:
        sample = [(a["lecture_id"], 100 * (int(a[score] == 2) - int(b[score] == 2)))
                  for a, b in matched(scope, ("full", comp), score) if a["question_type"] != TYPES[2]]
        ci.append({"condition": f"full vs {comp}", "metric": "accuracy_difference_pp",
                   **bootstrap(sample, repetitions, seed)})
    tables["statistics"] = ci
    full = quality([r for r in scope if r["condition"] == "full"], score)
    qa = full["exact_pct"]
    official = not review.synthetic and qa is not None and filters == Filters() and full["qa_n"] == 50
    tables["objectives"] = [
        {"metric": "Full 일반 완전 정답률", "target": 80, "unit": "%", "measured": qa, "n": full["qa_n"],
         "basis": "인간 확정 일반 50문항", "status": ("달성" if qa >= 80 else "미달성") if official else "검증 필요"},
        *({"metric": name, "target": target, "unit": "s", "measured": None, "n": 0,
           "basis": basis, "status": "검증 필요"}
          for name, target, basis in (("서비스 첫 응답 중앙값", 15, "일반 서비스 질문 전송부터 첫 텍스트"),
                                      ("서비스 전체 응답 중앙값", 30, "일반 서비스 질문 전송부터 정상 완료"),
                                      ("최신 강의 맥락 반영 지연", 10, "새 근거 발생부터 서비스 반영까지 직접 측정"))),
    ]
    return result


def incomplete_runs(review):
    rows = []
    for src in review.sources:
        original = src["payload"]
        if src["kind"] != "clue-original-evaluation" or original["blind"] is not None:
            continue
        failures = [r for r in original["answer_map"] if r["generation_failed"] is True]
        rows.append({"run_id": original["run_id"], "lecture_id": original["lecture_id"],
                     "sha256": src["sha"], "status": original["run"]["status"], "confirmed_failures": len(failures),
                     "failure_rows": failures if review.human_confirmed else None,
                     "diagnostic_count": len(original["run"]["diagnostics"]), "selected": src["active"]})
    return rows
